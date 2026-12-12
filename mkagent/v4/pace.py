"""Evaluation-only sector telemetry shared by visual agents and the native bot."""
import math


class Pace:
    def __init__(self,length,laps):
        self.width=float(length)/4
        self.count=laps*4
        self.next=1
        self.past=0.
        self.speed_time=0.
        self.active=0.
        self.sectors=[]

    def update(self,d0,d1,t,dt,speed,*,rescue=False,finish=False):
        self.speed_time+=abs(speed)*dt
        self.active+=dt
        while self.next<=self.count and (d1>=self.next*self.width or (finish and self.next==self.count)):
            goal=self.next*self.width
            fraction=max(0.,min(1.,(goal-d0)/(d1-d0))) if d1>d0 else 1.
            cross=t-dt+dt*fraction
            valid=not rescue and math.isfinite(d1-d0) and abs(d1-d0)<=3.5
            self.sectors.append({"lap":1+(self.next-1)//4,"sector":1+(self.next-1)%4,
                                 "seconds":round(max(0.,cross-self.past),3) if valid else None})
            self.past=cross
            self.next+=1

    def summary(self):
        return dict(mean_speed_m_s=self.speed_time/max(self.active,1e-9),sectors=self.sectors,
                    sector_definition="four equal arc-distance quarters per lap; teleport crossings null")
