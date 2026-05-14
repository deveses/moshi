# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import asyncio
import collections
import json
import queue
import multiprocessing
import sys
import time
import typing as tp
from enum import Enum

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import sentencepiece
import sounddevice as sd

from .client_utils import AnyPrinter, Printer, RawPrinter
import rustymimi
from moshi_mlx import models, utils

import huggingface_hub

SAMPLE_RATE = 24000
CHANNELS = 1
FRAME_SIZE = 1920
FRAME_DURATION_MS = 1000 * FRAME_SIZE / SAMPLE_RATE
DEFAULT_MIMI_MAX_SEQ_LEN = 8192


def hf_hub_download(repo, path: str) -> str:
    if repo is None or repo == "":
        raise ValueError(f"the --hf-repo flag is required to retrieve {path}")
    return huggingface_hub.hf_hub_download(repo, path)


class Stats:
    send_times: tp.List[float] = []
    model_times: tp.List[tp.Tuple[float, float]] = []
    recv_times: tp.List[float] = []


class PrinterType(Enum):
    TOKEN = 1
    PENDING = 2
    INFO = 3
    WARNING = 4
    ERROR = 5
    LAG = 6
    HEADER = 7
    EVENT = 8
    QSIZE = 9


def _format_audio_device(device: tp.Any, kind: str) -> str:
    selected = device
    if selected is None:
        default = _default_audio_device(kind)
        selected = None if default in (None, -1) else default
    try:
        info = sd.query_devices(selected, kind=kind)
        hostapi = sd.query_hostapis(info["hostapi"])["name"]
        channels = info[f"max_{kind}_channels"]
        rate = info["default_samplerate"]
        prefix = f"{selected}: " if selected is not None else "default: "
        return (
            f"{prefix}{info['name']} "
            f"({hostapi}, {channels} ch, default {rate:.0f} Hz)"
        )
    except Exception as exc:
        return (
            f"{selected if selected is not None else 'default'} "
            f"(details unavailable: {exc})"
        )


def _default_audio_device(kind: str) -> tp.Any:
    default = sd.default.device
    if isinstance(default, (list, tuple)):
        return default[0 if kind == "input" else 1]
    return default


def _parse_audio_device(device: str) -> int | str:
    try:
        return int(device)
    except ValueError:
        return device


def list_audio_devices() -> None:
    print(sd.query_devices())


class PerfStats:
    def __init__(self):
        self.active: dict[str, float] = {}
        self.durations: dict[str, list[float]] = {
            "encode": [],
            "model": [],
            "decode": [],
        }
        self.input_to_model_ms: list[float] = []
        self.input_to_audio_ms: list[float] = []
        self.pending_model_inputs: collections.deque[float] = collections.deque()
        self.pending_audio_inputs: collections.deque[float] = collections.deque()
        self.qsizes: list[int] = []
        self.lags = 0
        self.first_time: float | None = None
        self.last_time: float | None = None

    def add(self, e: dict[str, tp.Any]):
        now = e["time"]
        if self.first_time is None:
            self.first_time = now
        self.last_time = now
        event = e["event"]
        if event == "input":
            self.pending_model_inputs.append(now)
            self.pending_audio_inputs.append(now)
        elif event == "lag":
            self.lags += 1
        elif event == "qsize":
            self.qsizes.append(e["qsize"])
        elif event in ("encode", "s_get", "decode"):
            key = {"encode": "encode", "s_get": "model", "decode": "decode"}[event]
            self.active[key] = now
        elif event in ("encoded", "s_put", "decoded"):
            key = {"encoded": "encode", "s_put": "model", "decoded": "decode"}[event]
            start = self.active.pop(key, None)
            if start is not None:
                self.durations[key].append(1000 * (now - start))
            if event == "s_put" and self.pending_model_inputs:
                self.input_to_model_ms.append(
                    1000 * (now - self.pending_model_inputs.popleft())
                )
            elif event == "decoded" and self.pending_audio_inputs:
                self.input_to_audio_ms.append(
                    1000 * (now - self.pending_audio_inputs.popleft())
                )

    def summary_lines(self, final: bool = False) -> list[str]:
        lines = []
        label = "final" if final else "current"
        elapsed = None
        if self.first_time is not None and self.last_time is not None:
            elapsed = max(self.last_time - self.first_time, 1e-9)
            lines.append(f"[PERF] {label}: elapsed {elapsed:.1f}s, lags {self.lags}")
        else:
            lines.append(f"[PERF] {label}: no events yet")

        for key in ("encode", "model", "decode"):
            values = self.durations[key]
            if not values:
                lines.append(f"[PERF] {key}: no completed spans")
                continue
            arr = np.array(values, dtype=np.float64)
            rtf = arr.mean() / FRAME_DURATION_MS
            lines.append(
                f"[PERF] {key}: n={len(values)}, avg={arr.mean():.1f}ms, "
                f"p50={np.percentile(arr, 50):.1f}ms, p95={np.percentile(arr, 95):.1f}ms, "
                f"max={arr.max():.1f}ms, rtf={rtf:.2f}x"
            )

        model_steps = len(self.durations["model"])
        if elapsed is not None and model_steps:
            lines.append(
                f"[PERF] throughput: {model_steps / elapsed:.2f} model steps/s "
                f"({1000 / FRAME_DURATION_MS:.2f} needed for realtime)"
            )
        for label, values in (
            ("input->model_output", self.input_to_model_ms),
            ("input->decoded_audio", self.input_to_audio_ms),
        ):
            if values:
                arr = np.array(values, dtype=np.float64)
                lines.append(
                    f"[PERF] {label}: n={len(values)}, avg={arr.mean():.1f}ms, "
                    f"p50={np.percentile(arr, 50):.1f}ms, "
                    f"p95={np.percentile(arr, 95):.1f}ms, max={arr.max():.1f}ms"
                )
        if self.qsizes:
            arr = np.array(self.qsizes, dtype=np.float64)
            lines.append(
                f"[PERF] output queue: avg={arr.mean():.1f}, max={int(arr.max())}"
            )
        return lines


def full_warmup(audio_tokenizer, client_to_server, server_to_client):
    for i in range(4):
        pcm_data = np.array([0.0] * FRAME_SIZE).astype(np.float32)
        audio_tokenizer.encode(pcm_data)
        while True:
            time.sleep(0.01)
            data = audio_tokenizer.get_encoded()
            if data is not None:
                break
        client_to_server.put_nowait(data)
        if i == 0:
            continue
        audio_tokens = server_to_client.get()
        audio_tokenizer.decode(audio_tokens)
        while True:
            time.sleep(0.01)
            data = audio_tokenizer.get_decoded()
            if data is not None:
                break


def server(printer_q, client_to_server, server_to_client, args):
    model_file = args.moshi_weight
    tokenizer_file = args.tokenizer
    if model_file is None:
        if args.quantized == 8:
            model_file = hf_hub_download(args.hf_repo, "model.q8.safetensors")
        elif args.quantized == 4:
            model_file = hf_hub_download(args.hf_repo, "model.q4.safetensors")
        elif args.quantized is not None:
            raise ValueError(f"Invalid quantized value: {args.quantized}")
        else:
            model_file = hf_hub_download(args.hf_repo, "model.safetensors")
    if tokenizer_file is None:
        tokenizer_file = hf_hub_download(args.hf_repo, "tokenizer_spm_32k_3.model")
    steps = args.steps

    def log(s):
        printer_q.put_nowait((PrinterType.INFO, s))

    log(f"[SERVER] loading text tokenizer {tokenizer_file}")
    text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_file)  # type: ignore
    mx.random.seed(299792458)
    lm_config = models.config_v0_1()
    model = models.Lm(lm_config)
    model.set_dtype(mx.bfloat16)
    if args.quantized is not None:
        group_size = 32 if args.quantized == 4 else 64
        nn.quantize(model, bits=args.quantized, group_size=group_size)

    log(f"[SERVER] loading weights {model_file}")
    model.load_weights(model_file, strict=True)
    log("[SERVER] weights loaded")

    model.warmup()
    log("[SERVER] model warmed up")
    gen = models.LmGen(
        model=model,
        max_steps=steps + 5,
        text_sampler=utils.Sampler(),
        audio_sampler=utils.Sampler(),
        check=False,
    )

    server_to_client.put("start")
    log("[SERVER] connected!")
    printed_header = False
    try:
        while True:
            data = client_to_server.get()
            printer_q.put_nowait((PrinterType.EVENT, "s_get"))
            if not printed_header:
                printed_header = True
                printer_q.put_nowait((PrinterType.HEADER, ""))
            data = mx.array(data).transpose(1, 0)[:, :8]
            text_token = gen.step(data)
            text_token = text_token[0].item()
            audio_tokens = gen.last_audio_tokens()
            if text_token not in (0, 3):
                _text = text_tokenizer.id_to_piece(text_token)  # type: ignore
                _text = _text.replace("▁", " ")
                printer_q.put_nowait((PrinterType.TOKEN, _text))
            else:
                printer_q.put_nowait((PrinterType.PENDING, ""))
            if audio_tokens is not None:
                audio_tokens = np.array(audio_tokens).astype(np.uint32)
                server_to_client.put_nowait(audio_tokens)
            printer_q.put_nowait((PrinterType.EVENT, "s_put"))
    except KeyboardInterrupt:
        pass


def client(printer_q, client_to_server, server_to_client, args):
    mimi_file = args.mimi_weight
    if mimi_file is None:
        mimi_file = hf_hub_download(
            args.hf_repo, "tokenizer-e351c8d8-checkpoint125.safetensors"
        )
    input_queue = queue.Queue()
    output_queue = queue.Queue()
    audio_tokenizer = rustymimi.StreamTokenizer(  # type: ignore
        mimi_file, max_seq_len=args.mimi_max_seq_len
    )
    start = server_to_client.get()
    printer_q.put_nowait(
        (PrinterType.INFO, f"[CLIENT] received '{start}' from server, starting...")
    )

    full_warmup(audio_tokenizer, client_to_server, server_to_client)
    printer_q.put_nowait(
        (
            PrinterType.INFO,
            f"[AUDIO] input device: {_format_audio_device(args.input_device, 'input')}",
        )
    )
    printer_q.put_nowait(
        (
            PrinterType.INFO,
            f"[AUDIO] output device: {_format_audio_device(args.output_device, 'output')}",
        )
    )
    printer_q.put_nowait(
        (
            PrinterType.INFO,
            f"[AUDIO] sample_rate={SAMPLE_RATE}Hz, channels={CHANNELS}, "
            f"blocksize={FRAME_SIZE} ({FRAME_DURATION_MS:.0f}ms)",
        )
    )
    printer_q.put_nowait(
        (
            PrinterType.INFO,
            f"[AUDIO] mimi_max_seq_len={args.mimi_max_seq_len} "
            f"(~{args.mimi_max_seq_len / 25:.0f}s of Mimi transformer context)",
        )
    )

    async def send_loop():
        while True:
            await asyncio.sleep(0.001)
            try:
                pcm_data = input_queue.get(block=False)
                printer_q.put_nowait((PrinterType.EVENT, "encode"))
                audio_tokenizer.encode(pcm_data)
            except queue.Empty:
                continue

    async def recv_loop():
        while True:
            data = audio_tokenizer.get_decoded()
            if data is None:
                await asyncio.sleep(0.001)
                continue
            printer_q.put_nowait((PrinterType.EVENT, "decoded"))
            output_queue.put_nowait(data)

    input_token_frames = 0
    input_codebook_tokens = 0
    last_input_token_log = time.time()
    input_level_sum_squares = 0.0
    input_level_samples = 0
    input_level_peak = 0.0
    input_active_frames = 0
    last_input_level_log = time.time()

    async def send_loop2():
        nonlocal input_token_frames, input_codebook_tokens, last_input_token_log
        while True:
            data = audio_tokenizer.get_encoded()
            if data is None:
                await asyncio.sleep(0.001)
                continue
            shape = data.shape
            if len(shape) == 2:
                input_token_frames += shape[1]
                input_codebook_tokens += data.size
            else:
                input_codebook_tokens += data.size
            printer_q.put_nowait((PrinterType.EVENT, "encoded"))
            now = time.time()
            if (
                args.input_token_log_interval > 0
                and now - last_input_token_log >= args.input_token_log_interval
            ):
                printer_q.put_nowait(
                    (
                        PrinterType.INFO,
                        f"[AUDIO] input encoded: frames={input_token_frames}, "
                        f"codebook_tokens={input_codebook_tokens}, last_shape={shape}",
                    )
                )
                last_input_token_log = now
            client_to_server.put_nowait(data)

    async def recv_loop2():
        while True:
            try:
                audio_tokens = server_to_client.get(block=False)
            except queue.Empty:
                await asyncio.sleep(0.001)
                continue
            printer_q.put_nowait((PrinterType.EVENT, "decode"))
            audio_tokenizer.decode(audio_tokens)

    def on_input(in_data, frames, time_info, status):
        nonlocal input_level_sum_squares, input_level_samples, input_level_peak
        nonlocal input_active_frames, last_input_level_log
        if status:
            printer_q.put_nowait((PrinterType.WARNING, f"[AUDIO] input status: {status}"))
        in_data = in_data[:, 0].astype(np.float32)
        printer_q.put_nowait((PrinterType.EVENT, "input"))
        if args.input_level_stats:
            block_rms = float(np.sqrt(np.mean(in_data * in_data)))
            block_peak = float(np.max(np.abs(in_data)))
            input_level_sum_squares += float(np.sum(in_data * in_data))
            input_level_samples += in_data.size
            input_level_peak = max(input_level_peak, block_peak)
            if block_rms >= args.input_level_threshold:
                input_active_frames += 1
            now = time.time()
            if (
                args.input_level_log_interval > 0
                and now - last_input_level_log >= args.input_level_log_interval
                and input_level_samples > 0
            ):
                rms = np.sqrt(input_level_sum_squares / input_level_samples)
                active = input_active_frames > 0
                printer_q.put_nowait(
                    (
                        PrinterType.INFO,
                        f"[AUDIO] input level: rms={rms:.5f}, "
                        f"peak={input_level_peak:.5f}, active={active}, "
                        f"active_frames={input_active_frames}",
                    )
                )
                input_level_sum_squares = 0.0
                input_level_samples = 0
                input_level_peak = 0.0
                input_active_frames = 0
                last_input_level_log = now
        input_queue.put_nowait(in_data)

    in_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        blocksize=FRAME_SIZE,
        device=args.input_device,
        callback=on_input,
    )

    cnt_output = 0
    last_qsize = 0

    def on_output(out_data, frames, time_info, status):
        nonlocal cnt_output, last_qsize
        if status:
            printer_q.put_nowait((PrinterType.WARNING, f"[AUDIO] output status: {status}"))
        assert out_data.shape == (FRAME_SIZE, 1), out_data.shape
        cnt_output += 1
        qsize = output_queue.qsize()
        if last_qsize != qsize:
            last_qsize = qsize
            printer_q.put_nowait((PrinterType.QSIZE, qsize))
        try:
            pcm_data = output_queue.get(block=False)
            # TODO: handle other shapes by using some form of fifo/ring buffer.
            assert pcm_data.shape == (FRAME_SIZE,), pcm_data.shape
            out_data[:, 0] = pcm_data
        except queue.Empty:
            if cnt_output > 3:
                printer_q.put_nowait((PrinterType.LAG, ""))
            out_data.fill(0)

    out_stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        blocksize=FRAME_SIZE,
        device=args.output_device,
        callback=on_output,
    )

    async def go():
        with in_stream, out_stream:
            await asyncio.gather(recv_loop(), send_loop(), recv_loop2(), send_loop2())

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=str)
    parser.add_argument("--moshi-weight", type=str)
    parser.add_argument("--mimi-weight", type=str)
    parser.add_argument("-q", "--quantized", type=int, choices=[4, 8])
    parser.add_argument("--steps", default=4000, type=int)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument(
        "--mimi-max-seq-len",
        type=int,
        default=None,
        help=(
            "Maximum Mimi transformer sequence length. Defaults to a value large "
            "enough for --steps; increase together with --steps for longer runs."
        ),
    )
    parser.add_argument(
        "--input-device",
        type=_parse_audio_device,
        default=None,
        help="Input audio device index or name. Defaults to sounddevice's default input.",
    )
    parser.add_argument(
        "--output-device",
        type=_parse_audio_device,
        default=None,
        help="Output audio device index or name. Defaults to sounddevice's default output.",
    )
    parser.add_argument(
        "--list-audio-devices",
        action="store_true",
        help="List sounddevice audio devices and exit.",
    )
    parser.add_argument(
        "--stats-interval",
        default=10.0,
        type=float,
        help="Print cumulative performance stats every N seconds. Use 0 to disable.",
    )
    parser.add_argument(
        "--input-token-log-interval",
        default=2.0,
        type=float,
        help="Print cumulative input audio token counts every N seconds. Use 0 to disable.",
    )
    parser.add_argument(
        "--input-level-stats",
        action="store_true",
        help="Print microphone RMS/peak level stats.",
    )
    parser.add_argument(
        "--input-level-log-interval",
        default=1.0,
        type=float,
        help="Print microphone RMS/peak level every N seconds when --input-level-stats is set.",
    )
    parser.add_argument(
        "--input-level-threshold",
        default=0.01,
        type=float,
        help="RMS threshold used to mark an input audio frame as active.",
    )

    args = parser.parse_args()
    if args.list_audio_devices:
        list_audio_devices()
        return
    if args.mimi_max_seq_len is None:
        args.mimi_max_seq_len = max(DEFAULT_MIMI_MAX_SEQ_LEN, 2 * (args.steps + 16))

    if args.hf_repo is None:
        if args.quantized == 8:
            args.hf_repo = "kyutai/moshiko-mlx-q8"
        elif args.quantized == 4:
            args.hf_repo = "kyutai/moshiko-mlx-q4"
        elif args.quantized is None:
            args.hf_repo = "kyutai/moshiko-mlx-bf16"
        else:
            print(f"Invalid value for quantized {args.quantized}")
            sys.exit(1)

    client_to_server = multiprocessing.Queue()
    server_to_client = multiprocessing.Queue()
    printer_q = multiprocessing.Queue()

    printer: AnyPrinter
    if sys.stdout.isatty():
        printer = Printer()
    else:
        printer = RawPrinter()

    # Create two processes
    subprocess_args = printer_q, client_to_server, server_to_client, args
    p1 = multiprocessing.Process(target=client, args=subprocess_args)
    p2 = multiprocessing.Process(target=server, args=subprocess_args)

    # Start the processes
    p1.start()
    p2.start()
    events = []
    stats = PerfStats()
    last_stats = time.time()

    try:
        while p1.is_alive() and p2.is_alive():
            time.sleep(0.001)
            try:
                ty, value = printer_q.get_nowait()
                event = None
                if ty == PrinterType.TOKEN:
                    printer.print_token(value)
                elif ty == PrinterType.PENDING:
                    printer.print_pending()
                elif ty == PrinterType.INFO:
                    printer.log("info", value)
                elif ty == PrinterType.WARNING:
                    printer.log("warning", value)
                elif ty == PrinterType.ERROR:
                    printer.log("error", value)
                elif ty == PrinterType.LAG:
                    printer.print_lag()
                    event = {"event": "lag", "time": time.time()}
                elif ty == PrinterType.HEADER:
                    printer.print_header()
                elif ty == PrinterType.EVENT:
                    event = {"event": value, "time": time.time()}
                elif ty == PrinterType.QSIZE:
                    event = {"event": "qsize", "qsize": value, "time": time.time()}
                if event is not None:
                    events.append(event)
                    stats.add(event)
                if (
                    args.stats_interval > 0
                    and time.time() - last_stats >= args.stats_interval
                ):
                    for line in stats.summary_lines():
                        printer.log("info", line)
                    last_stats = time.time()
            except queue.Empty:
                continue
    except KeyboardInterrupt:
        printer.log("warning", "Interrupting, exiting connection.")
        p1.terminate()
        p2.terminate()

    for line in stats.summary_lines(final=True):
        printer.log("info", line)

    printer.log("info", "saving trace")
    chrome_events = []
    for e in events:
        name, ph, tid, args = "unk", "X", 1, {}
        event = e["event"]
        if event == "s_get":
            name, ph = "model", "B"
            tid = 3
        elif event == "s_put":
            name, ph = "model", "E"
            tid = 3
        elif event == "encode":
            name, ph = "encode", "B"
            tid = 1
        elif event == "encoded":
            name, ph = "encode", "E"
            tid = 1
        elif event == "decode":
            name, ph = "decode", "B"
            tid = 2
        elif event == "decoded":
            name, ph = "decode", "E"
            tid = 2
        elif event == "lag":
            name, ph = "lag", "i"
            tid = 2
        elif event == "qsize":
            name, ph = "qsize", "C"
            tid = 4
            args["qsize"] = e["qsize"]
        elif event == "input":
            name, ph = "input", "i"
            tid = 1
        else:
            printer.log("warning", f"unknown event {event}")
        chrome_events.append(
            {
                "name": name,
                "cat": "",
                "ph": ph,
                "ts": e["time"] * 1e6,
                "pid": 1,
                "tid": tid,
                "args": args,
            }
        )
    with open("mlx-trace.json", "w") as fobj:
        json.dump(chrome_events, fobj)

    # Wait for both processes to finish
    p1.join()
    p2.join()
    printer.log("info", "All done!")


if __name__ == "__main__":
    main()
