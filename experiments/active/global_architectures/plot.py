"""Plot all predeclared learning curves from saved histories; no inference."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for ax, name in zip(axes.flat, ('cnn', 'bigru', 'stft-power', 'stft-complex')):
        for lr, color in (('0.0003', '#31688e'), ('0.001', '#b94b35')):
            folder = args.checkpoint_dir / f'global_{name}_lr{lr}_seed42_validation'
            run = json.loads((folder / 'run.json').read_text())
            history = run['history']
            epochs = [h['epoch'] for h in history]
            ax.plot(epochs, [h['train_loss'] for h in history], '--', color=color, alpha=.75)
            ax.plot(epochs, [h['val_loss'] for h in history], color=color, label=f'LR {lr}')
            best = history[run['best_epoch']-1]
            ax.scatter(best['epoch'], best['val_loss'], color=color, s=30, zorder=5)
        ax.set(title=name, xlabel='Epoch', ylabel='BCE', ylim=(0, .57))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Full-record models: train (dashed), development fold 8 (solid)\nDots: minimum-BCE checkpoints; seed 42; no test evaluation')
    fig.tight_layout()
    out = Path(__file__).parent / 'tables' / 'learning_curves.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
