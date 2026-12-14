"""Generate the repository's deterministic English pipeline illustration."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

root = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(15, 8.0), dpi=180)
fig.patch.set_facecolor('#ffffff'); ax.set_xlim(0, 15); ax.set_ylim(0, 8); ax.axis('off')
navy='#18344b'; teal='#087f82'; purple='#73529b'; grey='#526477'
ax.text(.45,7.63,'TBClassifier',fontsize=26,fontweight='bold',color=navy,va='center')
ax.text(.47,7.23,'Invasive-front localization and nucleus-guided tumor bud region retrieval',fontsize=14,color=grey,va='center')

def panel(y, color, heading, sub):
    ax.add_patch(FancyBboxPatch((.35,y),14.3,2.52,boxstyle='round,pad=0.02,rounding_size=.15',fc='#f5f8fb',ec='#dce5ec',lw=1.1))
    ax.text(.57,y+2.22,heading,fontsize=15,fontweight='bold',color=color,va='center')
    ax.text(.57,y+1.93,sub,fontsize=10,color=grey,va='center')

def box(x,y,title,lines,color,w=2.49):
    ax.add_patch(FancyBboxPatch((x,y),w,1.23,boxstyle='round,pad=0.025,rounding_size=.10',fc='white',ec=color,lw=1.35))
    ax.text(x+w/2,y+.90,title,ha='center',va='center',color=color,fontsize=11,fontweight='bold')
    ax.text(x+w/2,y+.40,lines,ha='center',va='center',color=navy,fontsize=9.3,linespacing=1.35)

def arrow(x1,y1,x2,y2,color):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,color=color,lw=1.6))

xs=[.59,3.43,6.27,9.11,11.95]
panel(4.32,teal,'01  |  Invasive-front localization','Unsupervised tissue partitioning followed by spatial refinement')
items=[('WSI tiling','Level-0 H&E patches\n512 × 512; retain MPP'),('Frozen UNI','ViT-L / 16\n1,024-D patch embeddings'),('SCAN','Cosine kNN consistency\nTwo unlabeled clusters'),('Semantic mapping','Inspect clusters; assign\ntumor / non-tumor'),('Invasive front','Refined interface\n500 µm tumor-side band')]
for x,(a,b) in zip(xs,items):box(x,4.61,a,b,teal)
for x,xn in zip(xs,xs[1:]):arrow(x+2.50,5.22,xn-.04,5.22,teal)
panel(1.18,purple,'02  |  Tumor bud candidate scoring','Nucleus-anchored local context, binary classification and spatial retrieval')
items=[('HoVer-Net','256 × 256 subtiles\nNuclear instance masks'),('Context construction','Dilate masks; cache centers\n128 × 128 RGB + H crops'),('Swin-L encoder','Fine-tuned hierarchical\nTransformer; global pooling'),('Projection + MLP','Binary logit + SupCon\nWeighted BCE; sigmoid'),('Region heatmap','Spatial rescoring\nRank suspicious regions')]
for x,(a,b) in zip(xs,items):box(x,1.49,a,b,purple)
for x,xn in zip(xs,xs[1:]):arrow(x+2.50,2.10,xn-.04,2.10,purple)
# route between the two stages without crossing stage labels
ax.plot([13.2,13.2,1.84],[4.60,4.03,4.03],color=teal,lw=1.4)
arrow(1.84,4.03,1.84,3.73,teal)
ax.text(7.5,4.04,'     selected front patches     ',ha='center',va='center',fontsize=9,color=teal,bbox=dict(fc='white',ec='none',pad=1))
ax.add_patch(FancyBboxPatch((.42,.28),14.16,.63,boxstyle='round,pad=.02,rounding_size=.09',fc='#18344b',ec='none'))
ax.text(.68,.59,'OUTPUT',fontsize=10,fontweight='bold',color='#a8e2df',va='center')
ax.text(2.03,.59,'Pathologist-facing candidate map',fontsize=11,fontweight='bold',color='white',va='center')
ax.text(8.08,.59,'Research evaluation: candidate–manual box IoU, recall and top-k hits',fontsize=10,color='white',va='center')
fig.savefig(root/'img'/'pipeline.png',bbox_inches='tight',pad_inches=.12,dpi=180)
fig.savefig(root/'img'/'pipeline.svg',bbox_inches='tight',pad_inches=.12)
plt.close(fig)
