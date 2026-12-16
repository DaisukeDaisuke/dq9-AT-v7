"""Normalised DS encounter HUD. A battle label is *not* a field spawn."""
import cv2 as cv
import numpy as np

METAL='メタルスライム'


class BattleHUD:
    def __init__(self,font):
        text=np.hstack([font[c] for c in METAL]).astype(np.float32)
        self.metal=cv.GaussianBlur(text,(3,3),.48)

    def read(self,s):
        if s.shape!=(192,256,3):raise ValueError('normalised lower DS screen required')
        crop=s[:,12:244]
        gray=cv.cvtColor(s,cv.COLOR_BGR2GRAY)
        white=(gray[:,12:244]>122)&(np.ptp(crop,axis=2)<45)
        rows=np.count_nonzero(white,axis=1)
        # Native 4-party command panels, not video overlay coordinates.
        # Menus, dialogue and transitions lacking these controls abstain.
        bands=(range(32,37),range(67,73),range(107,113),range(147,153),range(186,191))
        hits=sum(any(rows[y]>=120 and rows[max(0,y-3)]<rows[y]-32 for y in band)
                 for band in bands)
        if hits<3:return None
        area=gray[45:191,115:251].astype(np.float32)
        _,score,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(area,self.metal,cv.TM_CCOEFF_NORMED))
        reply=dict(kind='battle',panel_lines=hits,encounter_species=None)
        if score>=.91:
            reply.update(encounter_species=3,score=round(score,4),xy=[x+115,y+45])
        return reply
