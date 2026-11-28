"""Procedural gauge images for non-load-bearing decorative display coupons."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image,ImageDraw

from .frame import Frame,Scene

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="balancefolio-display-coupon-b7-v1"
TRAINING_LABEL="B-7 · Mass tags and actual balance witnesses"


def display_coupon(index):
    y,x=np.indices((HEIGHT,WIDTH))
    chart=np.full((HEIGHT,WIDTH,3),[64,64,59],dtype=float)
    sheet=(x>=42)&(x<=427)&(y>=39)&(y<=248)
    light=2.1*np.sin(x/12)+3.3*np.cos((x+y)/17)+2*np.cos(y/15)
    chart[sheet]=[207,206,186]
    chart[sheet]+=light[sheet,None]
    lane=(x>=174)&(x<=297)&(y>=154)&(y<=169)
    chart[lane]=[125,125,116]
    axis=(x==235)&(y>=153)&(y<=175)
    chart[axis]=[73,73,67]
    if index==0:
        for mx,v in ((167,140),(246,140),(299,110)):
            chart[(x-mx)**2+(y-100)**2<8**2]=[v,v,v]
        seal=(x-246)**2+(y-140)**2<8**2
        chart[seal]=[146,61,55]
    if index in (1,2):
        xp=241 if index==1 else 229
        chart[(x==xp)&(y>=157)&(y<=165)]=[49,190,62]
    dark=(x-79)**2+(y-188)**2<70
    chart[dark]=[64,65,58]
    for at,color in ((76,[53,101,152]),(387,[163,91,61]),(409,[101,140,114])):
        chart[(abs(x-at)<8)&(y>=52)&(y<=61)]=color
    result=Image.fromarray(np.rint(chart.clip(0,255)).astype(np.uint8))
    draw=ImageDraw.Draw(result)
    draw.text((82,47),"B-7 / DISPLAY BALANCE WITNESS",fill=(69,73,60))
    draw.text((111,224),"CALIBRATED RULER    /    NATIVE RECORD",fill=(69,73,60))
    return np.asarray(result)


def survey_frames():
    when=datetime(2026,11,28,9,0,tzinfo=timezone.utc)
    labels=("B-7 · Original mass tags","B-7 · Right balance mark","B-7 · Left balance mark","B-7 · Plate reference")
    frames=[]
    for i,name in enumerate(labels):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i==0:
            native[100,299]=False
        if i in (1,2):
            native[226:230,61+i*13:73+i*13]=False
        scene=Scene.read({"name":name,"captured_at":(when+timedelta(minutes=i*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"B-7 calibrated display balance camera",
            "specimen_kind":"mass-reference" if i==0 else "balance-proof" if i<3 else "display-plate",
            "specimen_part":"balance-field","mm_per_pixel":.1,
            "notes":"Procedural source mass labels or separate reading of a calibrated balance ruler."},synthetic=True)
        frames.append(Frame(display_coupon(i),native,scene))
    return frames
