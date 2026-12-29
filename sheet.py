import pymupdf,sys
from PIL import Image
D=pymupdf.open('report_stripe.pdf'); P=[]
for g in D: q=g.get_pixmap(dpi=88); P.append(Image.frombytes('RGB',(q.width,q.height),q.samples))
w,h=P[0].size
for s in range(0,len(P),2):
    im=Image.new('RGB',(2*w+10,h),'#888')
    for i,q in enumerate(P[s:s+2]): im.paste(q,(i*(w+10),0))
    im.save(f'report_stripe_assets/pages/s{s//2+1}.png')
