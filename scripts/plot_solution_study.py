"""Render the Sionna solution checks from saved frame data and PGD iterates."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
navy,green,red,gray='#193955','#00776C','#BC451B','#5B7187'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#96a7b7','axes.titleweight':'bold','text.color':navy,'axes.labelcolor':navy,
 'xtick.color':navy,'ytick.color':navy,'axes.titlecolor':navy,'svg.hashsalt':'SionnaQPSK',
 'axes.axisbelow':True,'axes.titlesize':11,'pdf.fonttype':42})

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def plot(path):
    rows=read(path/'summary.csv')
    frames=read(path/'frames.csv')
    tr=read(path/'trace.csv')
    data=np.load(path/'example.npz')
    runs={'rayleigh':'Rayleigh','tdl_a':'TDL-A','tdl_d':'TDL-D'}
    if len(rows)!=15 or len(frames)!=1500:
        raise ValueError('Expected 15 conditions and 1,500 frames')
    def col(rs,k):
        return np.array([float(r[k]) for r in rs])
    def save(fig,name):
        fig.savefig(path/(name+'.svg'),metadata={'Date':None},bbox_inches='tight')
        fig.savefig(path/(name+'.png'),dpi=180,bbox_inches='tight')
        pdf.savefig(fig,bbox_inches='tight')
        plt.close(fig)
    # Same frame indices per seed for SNRs sharing random streams.
    rng=np.random.default_rng(12106)
    contrasts=[]
    for ch in runs:
        weights=rng.multinomial(20,np.full(20,.05),size=(10000,5)).reshape(-1,100)/100
        for r in (r for r in rows if r['channel']==ch):
            group=sorted([f for f in frames if (f['channel'],f['snr'])==(ch,r['snr'])],
                         key=lambda f:(int(f['seed']),int(f['frame'])))
            if len({(x['seed'],x['frame']) for x in group})!=100:
                raise ValueError('Duplicate / missing frames')
            delta=(col(group,'pgd_errors')-col(group,'clip_errors'))/768*100
            lo,hi=np.quantile(weights@delta,[.025,.975])
            contrasts.append(dict(channel=ch,snr=r['snr'],gain_percent=r['gain_percent'],
                                  delta_ber_pp=delta.mean(),low_pp=lo,high_pp=hi))
    with (path/'contrasts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=contrasts[0].keys())
        w.writeheader()
        w.writerows(contrasts)
    with PdfPages(path/'solution_figures.pdf') as pdf:
        fig,ax=plt.subplots(figsize=(6.2,3.45),layout='constrained')
        for name,label,color,ls in [('max_gap','Dual bound',navy,'-'),('max_error','Cost error vs. KKT',green,'-'),('max_mapping','Relative mapping',red,'--')]:
            ax.semilogy(col(tr,'iteration'),col(tr,name),label=label,color=color,lw=2,ls=ls)
        ax.axhline(1e-5,color=gray,ls=':',lw=1)
        ax.text(2,1.65e-5,'Mapping tolerance',color=gray,fontsize=9)
        ax.grid(axis='y',alpha=.2)
        ax.set(xlabel='PGD updates',ylabel='Maximum over 3,840 vectors',xlim=(0,len(tr)-1))
        ax.legend(frameon=False,fontsize=9,ncol=3,loc='lower left',bbox_to_anchor=(0,1))
        save(fig,'convergence')
        fig,axes=plt.subplots(1,2,figsize=(9.6,3.75),layout='constrained')
        for (ch,label),color,marker,off in zip(runs.items(),[navy,green,red],['o','s','^'],[-.32,0,.32]):
            rs=[r for r in contrasts if r['channel']==ch]
            snr=col(rs,'snr')
            axes[0].plot(snr,col(rs,'gain_percent'),label=label,color=color,marker=marker,lw=2)
            v=col(rs,'delta_ber_pp')
            axes[1].errorbar(snr+off,v,yerr=[v-col(rs,'low_pp'),col(rs,'high_pp')-v],
                            fmt=marker,color=color,ms=5,capsize=3,ls='none')
        axes[0].set(title='Nominal cost reduction vs. clipping',ylabel='Decrease in mean cost (%)')
        axes[0].legend(frameon=False,loc='upper left')
        axes[1].axhline(0,color=navy,lw=.9)
        axes[1].set(title='BER difference vs. clipping',ylabel='Box-PGD minus clipped ridge (pp)')
        for ax in axes:
            ax.grid(axis='y',alpha=.23)
            ax.set(xticks=snr,xlabel='SNR (dB)')
        save(fig,'paired_gain')
        fig,axes=plt.subplots(1,3,figsize=(10.8,4.2),layout='constrained')
        for ax,key,title in zip(axes,['ridge','pgd','robust'],['Ridge','Box-PGD','Robust95']):
            v=data[key].reshape(192,2,2)
            t=data['truth'].reshape(192,2,2)
            x,y=v[:,0,:].ravel(),v[:,1,:].ravel()
            errors=((v<0)!=(t<0))
            bad=errors.any(1).ravel()
            outside=(np.maximum(abs(x),abs(y))>1/np.sqrt(2)+1e-9).sum()
            c=1/np.sqrt(2)
            ax.add_patch(Rectangle((-c,-c),2*c,2*c,edgecolor=navy,facecolor='#eff5f7',lw=1.2))
            ax.axhline(0,color=gray,lw=.5)
            ax.axvline(0,color=gray,lw=.5)
            ax.scatter(x[~bad],y[~bad],s=11,c=green,alpha=.5,lw=0)
            ax.scatter(x[bad],y[bad],s=31,c=red,marker='x',lw=1.4)
            ax.set(xlim=(-2.25,1.55),ylim=(-2.25,1.55),xticks=[-2,-1,0,1],yticks=[-2,-1,0,1],aspect='equal',
                   xlabel=f'In-phase\n{outside} outside box   ·   {errors.sum()} bit errors',title=title)
        axes[0].set_ylabel('Quadrature')
        fig.suptitle('Rayleigh 10 dB, frame 0      /      Orange crosses mark symbols with a bit error',fontsize=12)
        save(fig,'constellations')
        fig,axes=plt.subplots(1,3,figsize=(10.9,3.65),layout='constrained',sharey=True)
        colors=['#eef4f5','#edac63','#c35422','#822b22','#4a1822']
        for ax,key,title in zip(axes,['clip','pgd','robust'],['Clipped ridge','Box-PGD','Robust95']):
            mat=((data[key]<0)!=(data['truth']<0)).sum(1).reshape(12,16).T
            ax.imshow(mat,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,5),5),
                      aspect='auto',origin='lower',interpolation='nearest')
            for tone,symbol in zip(*np.where(mat)):
                ax.text(symbol,tone,str(mat[tone,symbol]),ha='center',va='center',fontsize=8,
                        color=navy if mat[tone,symbol]==1 else 'white')
            ax.set(xticks=range(0,12,2),yticks=[0,3,6,9,12,15],xlabel='Payload symbol',title=f'{title}   /   {mat.sum()} errors')
        axes[0].set_ylabel('Subcarrier')
        fig.suptitle('Bit errors per resource element   ·   Rayleigh 10 dB, seed 12101, frame 0',fontsize=12)
        save(fig,'error_grid')
    print('Wrote',path/'solution_figures.pdf')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=ROOT/'results/solution_study')
    plot(parser.parse_args().results)
