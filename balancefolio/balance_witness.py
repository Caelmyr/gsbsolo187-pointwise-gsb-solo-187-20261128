"""Native instrument mass-label readings and independently captured balance marks."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points,rectangle
from .values import InputError,integer,rounded,sequence,value_range


def box_for(frame,options):
    height,width=frame.shape
    ys,xs=rectangle(options.get("points") or [[width*.17,height*.18],[width*.83,height*.82]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def box_members(shape,bounds):
    left,top,right,bottom=bounds
    mask=np.zeros(shape,dtype=bool)
    mask[top:bottom+1,left:right+1]=True
    return mask,[[left,top],[right,top],[right,bottom],[left,bottom]]


def checked_box(frame,raw):
    left,top,right,bottom=sequence(raw,"Saved balance-strip bounds",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def same_grid(current,source):
    if current.shape!=source.shape or current.metadata.orientation!=source.metadata.orientation:
        raise InputError("Use the same detector raster and axis direction for the balance witness.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use the same calibrated ruler spacing in both acquisitions.")


def marker_points(frame,bounds,raw,label,count):
    points=np.rint(image_points(raw,frame.shape,label,count,count)).astype(int).tolist()
    left,top,right,bottom=bounds
    if len({tuple(p) for p in points})!=len(points):
        raise InputError("Use separate original instrument marks.")
    if any(not left<=x<=right or not top<=y<=bottom for x,y in points):
        raise InputError("Keep each witness in the marked native instrument field.")
    return points


def native_value(frame,light,x,y):
    keep=bool(frame.valid[y,x])
    return {"x":x,"y":y,"original":keep,"rgb":frame.rgb[y,x].astype(int).tolist() if keep else None,
            "linear_light":float(light[y,x]) if keep else None}


def mass_sites(frame,bounds,options):
    left,top,right,bottom=bounds
    span=right-left
    y=round(top+(bottom-top)*.22)
    marks=options.get("mass_marks") or [[left+span*q,y] for q in (.19,.57,.79)]
    return marker_points(frame,bounds,marks,"Original mass code sites",3)


def area_planes(frame,bounds,points):
    scope,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    actual=scope&valid
    witness=np.zeros(frame.shape,dtype=bool)
    for x,y in points:
        witness[y,x]=actual[y,x]
    return outline,{"window_pixels":int(scope.sum()),"observed_pixels":int(actual.sum()),
                    "original_coverage":share(actual.sum(),scope.sum())}, {
        "main":np.where(actual,light,np.nan),"support":actual,"selection":witness,"uncertain":scope&~valid}


def axis_fields(frame,bounds,options):
    left,top,right,bottom=bounds
    origin=integer(options.get("origin_x",round((left+right)/2)),"Balance datum x",left,right)
    row=integer(options.get("witness_row",round(top+(bottom-top)*.81)),"Original marked ruler row",top,bottom)
    width=integer(options.get("witness_halfwidth",10),"Original ruler half-span",1,300)
    if origin-width<left or origin+width>right:
        raise InputError("The complete ruler window needs to lie inside the witness field.")
    return origin,row,width


def label_values(frame,sites,origin,zero,step):
    light,_=luminance_from_frame(frame)
    ruler=frame.metadata.mm_per_pixel
    data=[]
    for x,y in sites:
        observed=native_value(frame,light,x,y)
        mass=(observed["rgb"][0]-zero)/step if observed["original"] else None
        if mass is not None and mass<0:
            raise InputError("The observed mass code is below the instrument zero.")
        data.append({**observed,"axis_offset_mm":(x-origin)*ruler,"mass_g":mass})
    return data


def balance_ledger(frame,options):
    bounds=box_for(frame,options)
    origin,row,width=axis_fields(frame,bounds,options)
    markers=mass_sites(frame,bounds,options)
    code_zero=integer(options.get("mass_code_zero",20),"Mass-code zero",0,254)
    code_step=value_range(options.get("mass_code_step",30),"Native channel units per gram",.01,255.)
    clip=integer(options.get("clip_x",origin),"Marked clip center",bounds[0],bounds[2])
    clip_mass=value_range(options.get("clip_mass",2),"Clip mass in grams",0,600)
    stamp=marker_points(frame,bounds,[options.get("stamp") or [origin,row-1]],"Original seal point",1)[0]
    rows=label_values(frame,markers,origin,code_zero,code_step)
    known=[rec for rec in rows if rec["mass_g"] is not None]
    represented=sum(rec["mass_g"] for rec in known)
    moment=sum(rec["mass_g"]*rec["axis_offset_mm"] for rec in known)
    nominal=(moment+(clip-origin)*frame.metadata.mm_per_pixel*clip_mass)/(represented+clip_mass) if represented+clip_mass>0 else None
    outline,coverage,planes=area_planes(frame,bounds,[*markers,stamp,[origin,row]])
    return {
        "title":"Balance tag ledger","annotation":outline,"original_mass_tags":rows,
        "statistics":{**coverage,"known_mass_g":rounded(represented,8),"known_moment_g_mm":rounded(moment,8),
            "unread_mass_tags":sum(not rec["original"] for rec in rows),
            "nominal_known_center_mm":rounded(nominal,8) if nominal is not None else None},
        "guidance":{"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
            "scale_mm":frame.metadata.mm_per_pixel,"mass_marks":markers,"origin_x":origin,
            "witness_row":row,"witness_halfwidth":width,"clip_x":clip,"clip_mass":clip_mass,"stamp":stamp,
            "mass_code_zero":code_zero,"mass_code_step":code_step},
        "legend":"Records actual original instrument mass codes and the nominal offset from measured labels.",
    },planes


def hanging_witness(current,source,options):
    same_grid(current,source)
    guide=options.get("balance_finding")
    bounds=box_for(source,options) if guide is None else checked_box(source,guide.get("bounds_xyxy"))
    if guide is not None and (guide.get("grid")!=list(source.shape) or guide.get("orientation")!=source.metadata.orientation):
        raise InputError("Choose the saved balance ruler of this original grid.")
    origin,row,width=axis_fields(source,bounds,guide or options)
    minimum=integer(options.get("green_gap",44),"Minimum live witness color separation",1,240)
    light,_=luminance_from_frame(current)
    candidates=[]
    for x in range(origin-width,origin+width+1):
        if current.valid[row,x]:
            r,g,b=map(int,current.rgb[row,x])
            if g-max(r,b)>=minimum:
                candidates.append(native_value(current,light,x,row))
    winner=candidates[0] if len(candidates)==1 else None
    outline,coverage,planes=area_planes(current,bounds,[(x,row) for x in range(origin-width,origin+width+1)])
    return {
        "title":"Hanging proof","annotation":outline,"position":{"original_origin_x":origin,"row":row,
            "observed_balance_mark":winner,"candidates":candidates},
        "statistics":{**coverage,"observed_marks":len(candidates),
            "native_ruler_pixels":int(current.valid[row,origin-width:origin+width+1].sum()),
            "absolute_balance_offset_mm":rounded(abs(winner["x"]-origin)*current.metadata.mm_per_pixel,8)
                    if winner is not None else None},
        "legend":"Reports actual live balance marker position and unsigned ruler displacement.",
    },planes


def native_balance_row(frame,options):
    bounds=box_for(frame,options)
    left,top,right,bottom=bounds
    row=integer(options.get("row",int(round((top+bottom)/2))),"Original native balance row",top,bottom)
    light,_=luminance_from_frame(frame)
    pix=[native_value(frame,light,x,row) for x in range(left,right+1)]
    outline,coverage,planes=area_planes(frame,[left,row,right,row],[(x,row) for x in range(left,right+1)])
    return {"title":"Native balance row","annotation":outline,"profile":pix,"statistics":coverage,
            "legend":"Reads each independent source position and original acquisition support."},planes
