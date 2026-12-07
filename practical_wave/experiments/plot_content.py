"""Render phase addressing and plasticity controls from the saved experiment."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def paired_bars(axis, labels, first, second, first_label, second_label):
    x = np.arange(len(labels))
    width = .34
    axis.bar(x-width/2,first,width,color='#146C82',label=first_label)
    axis.bar(x+width/2,second,width,color='#B44524',label=second_label)
    axis.set_xticks(x,labels,fontsize=9)
    axis.set_ylim(0,108)
    axis.set_ylabel('Точность, %')
    axis.legend(loc='upper right',fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('practical_wave/results/memory/content_routing.json'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/reports/content_routing.png'))
    args = parser.parse_args()
    rows = json.loads(args.input.read_text())['conditions']
    fig,axes = plt.subplots(1,3,figsize=(14.4,4.1),layout='constrained')

    names = ['energy','short','time_shuffled_queries','bistable']
    observed = rows['64_overlap']
    paired_bars(axes[0],['Только\nэнергия','Первые\n4 отсчёта','Порядок\nперемешан','Полный\nпрофиль'],
                [100*observed[k]['accuracy']['updated'] for k in names],
                [100*observed[k]['accuracy']['untouched'] for k in names],
                'Изменённые','Нетронутые')
    axes[0].set_title('Выбор без пилота, 64 пары')

    names = ['bistable','protected','protected_local','protected_diffusion']
    observed = rows['128_overlap']
    paired_bars(axes[1],['Обычная\nзапись','Защита','Защита\nи торможение','Защита\nи диффузия'],
                [100*observed[k]['accuracy']['updated'] for k in names],
                [100*observed[k]['accuracy']['untouched'] for k in names],
                'Изменённые','Нетронутые')
    axes[1].set_title('Защита записи, 128 пар')

    names = ['stateless','blend_no_hold','bistable']
    paired_bars(axes[2],['Одна\nветвь','Не более\nдвух ветвей','Две ветви\nи удержание'],
                [100*rows['64_quiet'][k]['choice_accuracy'] for k in names],
                [100*rows['64_unannounced'][k]['choice_accuracy'] for k in names],
                'Пропуск внутри режима','Пропуск при смене')
    axes[2].set_title('Устойчивость маршрута, 64 пары')

    for axis in axes:
        axis.grid(axis='y',alpha=.22)
        axis.set_axisbelow(True)
        axis.spines[['top','right']].set_visible(False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=150)


if __name__ == '__main__':
    main()
