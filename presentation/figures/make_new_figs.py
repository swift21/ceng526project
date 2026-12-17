import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as pa, pandas as pd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15})
INK='#1B2430'; MUT='#6B7280'; GRID='#E5E7EB'
C=['#C2491F','#2B6CB0','#2F855A','#805AD5']
# ---------- reshuffle diagram ----------
fig=plt.figure(figsize=(15,6.2),dpi=150)
ax=fig.add_axes([0.02,0.06,0.36,0.86]); ax.set_xlim(-1.2,16.2); ax.set_ylim(17.4,-1.6); ax.axis('off')
for r in range(16):
    for c in range(16):
        ax.add_patch(pa.Rectangle((c,r),1,1,fc='white',ec='#D1D5DB',lw=0.6))
threads={0:C[0],1:C[1],4:C[2]}
def cells(i):
    col=i//4; out=[]
    for b in [0,1]:
        for row in [2*(i%4),2*(i%4)+1,2*(i%4+4),2*(i%4+4)+1]: out.append((row,col+8*b))
    return out
for t,col in threads.items():
    for k,(r,c) in enumerate(cells(t)):
        ax.add_patch(pa.Rectangle((c,r),1,1,fc=col,ec='white',lw=1.2))
        ax.text(c+.5,r+.52,str(k),ha='center',va='center',color='white',fontsize=10,weight='bold')
ax.text(8,-0.9,'one 16×16 tile of B (K rows × N columns)',ha='center',fontsize=15,color=INK)
ax.text(-0.5,8,'K',ha='center',va='center',color=MUT,fontsize=14)
ax.text(8,16.9,'N',ha='center',va='center',color=MUT,fontsize=14)
ax.plot([8,8],[0,16],color=INK,lw=1.5,ls=(0,(4,3)))
# right side
ax2=fig.add_axes([0.42,0.06,0.57,0.86]); ax2.set_xlim(0,10.4); ax2.set_ylim(7.2,0); ax2.axis('off')
ax2.text(0,0.55,'stored in memory: each thread’s 8 values, packed in this order',fontsize=15,color=INK)
def word(y,t,col,label):
    order=[0,2,4,6,1,3,5,7]
    ax2.text(0,y+0.45,label,fontsize=14,color=INK,va='center')
    for j,k in enumerate(order):
        x=2.3+j*0.72
        ax2.add_patch(pa.Rectangle((x,y),0.68,0.9,fc=col,ec='white',lw=1.5))
        ax2.text(x+.34,y+.47,str(k),ha='center',va='center',color='white',fontsize=13,weight='bold')
    ax2.text(2.3+8*0.72+0.15,y+0.45,'= one 32-bit word',fontsize=13,color=MUT,va='center')
word(1.2,0,C[0],'thread 0'); word(2.4,1,C[1],'thread 1'); word(3.6,4,C[2],'thread 4')
ax2.text(0,5.3,'× 4 tiles along N  →  4 words = one 16-byte load per thread',fontsize=15,color=INK,weight='bold')
ax2.text(0,6.1,'numbers = position in the Tensor Core B-fragment of that thread',fontsize=13,color=MUT)
fig.savefig('reshuffle.png',facecolor='white'); plt.close(fig)

# ---------- e2e charts ----------
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','reproduction')+'/'
a=pd.read_csv(R+'results_cloud/a10g-full-llama2/results/table2_e2e.csv')
l=pd.read_csv(R+'run_clean_20261217_0003/results/table2_e2e.csv')
fig,axs=plt.subplots(1,2,figsize=(16,6.4),dpi=150,sharey=True)
def panel(ax,b,ours,paper,lo,lp,title):
    ax.plot(b,paper,'o--',color=MUT,lw=2,ms=9,mfc='white',mew=2,label=lp)
    ax.plot(b,ours,'o-',color=C[0],lw=2.5,ms=9,label=lo)
    ax.set_xscale('log',base=2); ax.set_xticks(b); ax.set_xticklabels(b)
    ax.set_ylim(0.8,3.4); ax.axhline(1,color=INK,lw=1)
    ax.grid(axis='y',color=GRID); ax.set_axisbelow(True)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(MUT); ax.spines['bottom'].set_color(MUT)
    ax.set_xlabel('batch size'); ax.set_title(title,loc='left',fontsize=17,color=INK,pad=12)
    ax.legend(frameon=False,loc='upper right',fontsize=14)
panel(axs[0],a.batch,a.speedup,a['A10, Llama-2-7B (paper)'],'ours (cloud A10, PyTorch decoder)','paper (A10, vLLM)','A10, Llama-2-7B')
panel(axs[1],l.batch,l.speedup,l['3090, Llama-2-7B (paper)'],'ours (RTX 3060 Laptop, TinyLlama 1.1B)','paper (RTX 3090, Llama-2-7B, vLLM)','GeForce Ampere: laptop vs paper’s 3090')
axs[0].set_ylabel('end-to-end decode speedup vs FP16')
fig.tight_layout(); fig.savefig('e2e.png',facecolor='white'); plt.close(fig)
