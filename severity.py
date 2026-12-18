import cv2
import numpy as np

def estimate(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    green=cv2.inRange(hsv,(35,45,35),(95,255,255))
    suspect=cv2.inRange(hsv,(5,55,30),(34,255,255))
    candidate=cv2.bitwise_or(green,suspect)
    candidate=cv2.morphologyEx(candidate,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours,_=cv2.findContours(candidate,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    leaf=np.zeros_like(candidate)
    if not contours: return None,leaf
    cv2.drawContours(leaf,[max(contours,key=cv2.contourArea)],-1,255,-1)
    area=cv2.countNonZero(leaf)
    if area<rgb.shape[0]*rgb.shape[1]*.05: return None,leaf
    affected=cv2.bitwise_and(suspect,leaf)
    return 100*cv2.countNonZero(affected)/area,affected
