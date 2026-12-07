"""Render the experimental summary from saved measurements."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('practical_wave/results/memory'))
    parser.add_argument('--output', type=Path, default=Path('practical_wave/reports/memory_results.png'))
    args = parser.parse_args()
    overwrite = json.loads((args.results/'overwrite.json').read_text())
    acoustic = json.loads((args.results/'acoustic.json').read_text())
    latch = json.loads((args.results/'latch_stress.json').read_text())
    fig, axes = plt.subplots(1,3,figsize=(13.5,4.),layout='constrained')
    colors = {'additive':'#146C82','delta':'#B44524','lookup':'#586069'}
    count = [int(value) for value in overwrite['overwrite']]
    ax = axes[0]
    for rule in ('additive','delta'):
        for kind, marker, style in [('rewritten','o','-'),('untouched','s','--')]:
            y = [100*overwrite['overwrite'][str(n)]['64'][rule]['accuracy'][kind] for n in count]
            ax.plot(count,y,marker=marker,ls=style,c=colors[rule],label=f'{rule.title()}, {kind}')
    ax.set(title='Synthetic overwrite, 64 key modes',xlabel='Associations',ylabel='Accuracy (%)',xticks=count)
    ax.legend(fontsize=8,loc='lower left')

    ax = axes[1]
    x = range(3)
    for rule in ('additive','delta','lookup'):
        for kind, marker, style in [('rewritten','o','-'),('untouched','s','--')]:
            y = [100*acoustic['cases'][f'4_shot_{s}']['accuracy'][rule][kind] for s in ('clean','10','0')]
            ax.plot(x,y,marker=marker,ls=style,c=colors[rule],label=f'{rule.title()}, {kind}')
    ax.set(title='Held-out voices, four examples',xlabel='Query SNR (dB)',xticks=list(x),xticklabels=['Clean','10','0'])
    ax.legend(fontsize=7,loc='upper right')

    ax = axes[2]
    noise = latch['noise_half_range']
    records = [latch['results'][str(n)] for n in noise]
    ax.plot(noise,[100*r['bistable'][-1] for r in records],marker='o',c=colors['delta'],label='Bistable')
    gru_min = [100*min(sequence[-1] for sequence in r['gru_by_seed'].values()) for r in records]
    gru_max = [100*max(sequence[-1] for sequence in r['gru_by_seed'].values()) for r in records]
    ax.fill_between(noise,gru_min,gru_max,label='GRU (three seeds)',color=colors['additive'],alpha=.25)
    ax.plot(noise,gru_min,c=colors['additive'])
    ax.axhline(50,color='#8E989F',ls=':',lw=1)
    ax.set(title='One bit after 4096 ticks',xlabel='Bounded input noise (half-range)')
    ax.legend(fontsize=8,loc='lower left')
    for ax in axes:
        ax.set_ylim(0,105)
        ax.grid(axis='y',alpha=.19)
        ax.spines[['top','right']].set_visible(False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=150)


if __name__ == '__main__':
    main()
