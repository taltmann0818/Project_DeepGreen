"""Shared PDF forecast plots. Keep individual candles and paths local."""
import numpy as np
from reportlab.lib.colors import HexColor

INK, GRAY = "#122d39", "#435d6a"


def line_chart(p, top, height, paths, ticks, colors, fmt=".2f", x=None):
    values = np.asarray(list(paths.values()))
    assert values.ndim==2 and np.isfinite(values).all()
    lo,hi = values.min(),values.max()
    x = np.arange(values.shape[1]) if x is None else np.asarray(x)
    assert len(x)==values.shape[1] and np.all(np.diff(x)>0)
    xs = 88+466*(x-x[0])/(x[-1]-x[0])
    def y(v):
        return top+height*(hi-v)/max(hi-lo,1e-12)
    for level in np.linspace(lo,hi,5):
        p.text(80,y(level)+3,format(level,fmt),8,GRAY,right=True)
        p.rule(87,y(level),557,y(level))
    for name,vals in paths.items():
        for i in range(1,len(xs)):
            p.rule(xs[i-1],y(vals[i-1]),xs[i],y(vals[i]),colors[name],1.65)
        if len(xs)<10:
            for xx,v in zip(xs,vals):
                p.c.setFillColor(HexColor(colors[name]))
                p.c.circle(xx,792-y(v),2.6,stroke=0,fill=1)
    for i,label in ticks.items():
        p.text(xs[i]-p.c.stringWidth(label,"Helvetica",8)/2,top+height+15,label,8,GRAY)


def legend(p,y,colors):
    for i,(name,col) in enumerate(colors.items()):
        x = 44+i*525/len(colors)
        p.rule(x,y-3,x+14,y-3,col,2.3)
        p.text(x+19,y,name,9,col,True)


def candle_chart(p,bars,paths,colors,bands):
    """Draw actual OHLCV history and future with close forecasts on the same price scale.

    bars end at the final forecast session. bands are (lower, upper, fill) arrays from
    outer to inner for one explicitly identified model. Future slots are enlarged.
    """
    data = bars[["open","high","low","close","volume"]].values
    horizon = len(next(iter(paths.values())))
    anchor = len(data)-horizon-1
    assert anchor>2 and horizon>0 and np.isfinite(data).all()
    assert all(len(v)==horizon for v in paths.values())
    xs = np.r_[np.linspace(83,347,anchor+1),np.linspace(347,545,horizon+1)[1:]]
    now = data[anchor,3]
    values = np.concatenate([data[:,1],data[:,2],*paths.values(),*[a for lo,hi,_ in bands for a in (lo,hi)]])
    assert np.isfinite(values).all() and values.min()>0
    lo,hi = np.floor(values.min()),np.ceil(values.max())
    def y(v):
        return 153+244*(hi-v)/max(hi-lo,1e-10)
    p.text(44,134,"Price  /  USD",9,GRAY,True)
    p.text(347,134,"Decision close",9,GRAY,True,True)
    p.text(389,134,"Next sessions  /  expanded",9,GRAY,True)
    for level in np.linspace(lo,hi,6):
        p.text(72,y(level)+3,f"{level:.1f}",8,GRAY,right=True)
        p.rule(77,y(level),566,y(level))
    for low,high,color in bands:
        assert len(low)==len(high)==horizon and np.all(np.asarray(low)<=np.asarray(high))
        poly = p.c.beginPath()
        poly.moveTo(xs[anchor],792-y(now))
        for xx,v in [*zip(xs[anchor+1:],low),*zip(xs[:anchor:-1],high[::-1])]:
            poly.lineTo(xx,792-y(v))
        poly.close()
        p.c.setFillColor(HexColor(color))
        p.c.drawPath(poly,fill=1,stroke=0)
    p.text(44,426,"Volume  /  million shares",9,GRAY,True)
    vmax = data[:,-1].max()
    p.text(72,445,f"{vmax/1e6:.0f}",8,GRAY,right=True)
    p.rule(77,442,566,442)
    p.rule(77,499,566,499)
    for i,(xx,(o,h,l,c,v)) in enumerate(zip(xs,data)):
        col = "#92a2ac" if i<=anchor else ("#19815d" if c>=o else "#ce5049")
        width = min(7,150/anchor) if i<=anchor else 10
        p.rule(xx,y(l),xx,y(h),col,1.1)
        p.rule(xx,y(o),xx,y(c)+(.5 if o==c else 0),col,width)
        p.rule(xx,499,xx,499-57*v/vmax,col,width)
    p.c.setDash(3,2)
    p.rule(xs[anchor],141,xs[anchor],500,GRAY,.85)
    p.c.setDash()
    for i in range(anchor+1,len(xs)):
        p.rule(xs[i-1],y(data[i-1,3]),xs[i],y(data[i,3]),INK,1.4)
        p.c.setFillColor(HexColor(INK))
        p.c.circle(xs[i],792-y(data[i,3]),2.3,stroke=0,fill=1)
    for name,pred in paths.items():
        vals = np.r_[now,pred]
        for i in range(1,horizon+1):
            xx = xs[anchor+i]
            p.rule(xs[anchor+i-1],y(vals[i-1]),xx,y(vals[i]),colors[name],1.9)
            p.c.setFillColor(HexColor(colors[name]))
            p.c.circle(xx,792-y(vals[i]),2.6,stroke=0,fill=1)
    for i in [0,anchor//2,*range(anchor,len(xs))]:
        p.text(xs[i]-13,514,bars.datetime.iloc[i].strftime("%b %d"),8,GRAY)
