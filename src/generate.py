"""
Music NST — Inference Script
==============================
Transfer musical style from one audio file to another.

Usage examples:
  # Basic style transfer
  python generate.py --content beethoven.wav --style miles_davis.wav

  # Multi-style blend  (jazz 60% + electronic 40%)
  python generate.py --content piano.wav \
                     --style jazz.wav electronic.wav \
                     --weights 0.6 0.4

  # Load a pre-trained feature extractor
  python generate.py --content a.wav --style b.wav \
                     --checkpoint models/best_extractor.pt

  # More style influence
  python generate.py --content a.wav --style b.wav \
                     --style_weight 1e7 --n_iter 500
"""

import argparse
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from audio_processor import AudioProcessor, AudioConfig
from music_nst import MusicNST, MultiStyleBlender


def parse_args():
    p = argparse.ArgumentParser(
        description="Neural Style Transfer for Music",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--content",    required=True,            help="Content audio file (.wav)")
    p.add_argument("--style",      required=True, nargs="+", help="Style audio file(s) (.wav)")
    p.add_argument("--output",     default="output.wav",     help="Output audio path")
    p.add_argument("--weights",    type=float, nargs="*",    help="Per-style blend weights (must sum to 1)")
    p.add_argument("--checkpoint", default=None,             help="Pre-trained feature extractor .pt")
    p.add_argument("--n_iter",     type=int, default=300,    help="NST optimisation iterations")
    p.add_argument("--lr",         type=float, default=0.02, help="Optimiser learning rate")
    p.add_argument("--style_weight", type=float, default=1e6)
    p.add_argument("--content_weight", type=float, default=1.0)
    p.add_argument("--tv_weight",  type=float, default=1e-4)
    p.add_argument("--init",       choices=["content","style","noise"], default="content")
    p.add_argument("--device",     default="cpu")
    p.add_argument("--sr",         type=int, default=22050,  help="Sample rate")
    p.add_argument("--duration",   type=float, default=10.0, help="Clip duration (seconds)")
    p.add_argument("--save_spec",  action="store_true",      help="Also save spectrograms as .npy")
    p.add_argument("--log",        action="store_true",      help="Save loss history to JSON")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────
    cfg       = AudioConfig(sample_rate=args.sr, duration=args.duration)
    processor = AudioProcessor(cfg)

    nst = MusicNST(device=args.device, n_iter=args.n_iter, lr=args.lr)
    nst.STYLE_WEIGHT   = args.style_weight
    nst.CONTENT_WEIGHT = args.content_weight
    nst.TV_WEIGHT      = args.tv_weight

    if args.checkpoint and os.path.isfile(args.checkpoint):
        import torch
        state = torch.load(args.checkpoint, map_location=args.device)
        nst.extractor.load_state_dict(state)
        print(f"Loaded feature extractor from {args.checkpoint}")

    # ── Load audio ─────────────────────────────────────────────
    print(f"\nLoading content: {args.content}")
    content_audio = processor.load_audio(args.content)
    content_spec  = processor.waveform_to_melspec(content_audio)
    print(f"  spectrogram shape: {content_spec.shape}")

    style_specs = []
    for path in args.style:
        print(f"Loading style:   {path}")
        s_audio = processor.load_audio(path)
        s_spec  = processor.waveform_to_melspec(s_audio)
        style_specs.append(s_spec)
        print(f"  spectrogram shape: {s_spec.shape}")

    # ── Style Transfer ─────────────────────────────────────────
    if len(style_specs) == 1:
        print(f"\nRunning NST ({args.n_iter} iterations)…")
        result_spec, history = nst.transfer(
            content_spec, style_specs[0],
            init=args.init, verbose=True,
        )
    else:
        weights = args.weights or [1.0 / len(style_specs)] * len(style_specs)
        assert len(weights) == len(style_specs), "Number of weights must match number of style files"
        print(f"\nRunning multi-style blend ({args.n_iter} iterations)…")
        blender = MultiStyleBlender(nst)
        result_spec, history = blender.blend(content_spec, style_specs, weights)

    # ── Reconstruct audio ──────────────────────────────────────
    print("\nReconstructing audio via Griffin-Lim…")
    result_audio = processor.melspec_to_waveform(result_spec)
    processor.save_audio(args.output, result_audio)
    print(f"\n✓ Generated audio saved to: {args.output}")

    if args.save_spec:
        spec_path = args.output.replace(".wav", "_spectrogram.npy")
        np.save(spec_path, result_spec)
        print(f"✓ Spectrogram saved to: {spec_path}")

    if args.log and history:
        log_path = args.output.replace(".wav", "_loss.json")
        with open(log_path, "w") as f:
            json.dump(history, f, indent=2)
        print(f"✓ Loss history saved to: {log_path}")

    # ── Summary ────────────────────────────────────────────────
    print("\n─── Summary ───────────────────────────────")
    print(f"  Content:        {args.content}")
    for i, p in enumerate(args.style):
        w = (args.weights[i] if args.weights else 1.0 / len(args.style))
        print(f"  Style [{i}]:     {p}  (weight={w:.2f})")
    print(f"  Output:         {args.output}")
    print(f"  Style weight:   {args.style_weight:.0e}")
    print(f"  Iterations:     {args.n_iter}")
    print(f"  Init:           {args.init}")
    if history:
        final = history[-1]
        print(f"  Final loss:     {final[1]:.4f}  "
              f"(content={final[2]:.4f}, style={final[3]:.4f})")


if __name__ == "__main__":
    main()
