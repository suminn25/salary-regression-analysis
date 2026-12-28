import csv
from files import ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


dark, light, accent = '#5032B9', '#B7ACEA', '#DD663F'
fig, ax = plt.subplots(figsize=(9,4.5),layout='constrained')
ax.spines[['top','right']].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='y',alpha=.16)
rows = read('coefficients.csv')[1:]
for r in rows:
    ax.plot([float(r['lower_95']),float(r['upper_95'])],[r['term']]*2,lw=3,color=light)
    ax.scatter(float(r['estimate']),r['term'],s=70,color=dark,zorder=3)
ax.set_xlabel('Adjusted coefficient and 95% interval (10,000 KRW)')
ax.margins(y=.25)
ax.set_title('Pay model estimates',loc='left',pad=13,weight='bold',fontsize=15)
fig.savefig(ROOT/'results/overview.png',dpi=145)
