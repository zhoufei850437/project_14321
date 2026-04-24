# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:45:22 2020

@author: Administrator
"""
import numpy as np
import math
import ctypes
#import tf_predict

def CDLL_Threshold_and_STALTA(wav):
    channel=wav.shape[0]
    sanple_point=wav.shape[1]
    num_chan = ctypes.c_int(channel)
    num_samp = ctypes.c_int(sanple_point)
    
    wav_float=wav.astype(np.float32)
    samp_amp=( (ctypes.c_float * sanple_point) * channel) (*np.ctypeslib.as_ctypes(wav_float)) 
    # for i in range(channel):
    #     samp_amp[i] = np.ctypeslib.as_ctypes(wav_float[i])
    pointet_samp_amp = (ctypes.POINTER(ctypes.c_float)* sanple_point) (* samp_amp)
    
    pick_time_P = (ctypes.c_int * channel)()
    min_trig_channel = ctypes.c_int(4)
    min_trig_window = ctypes.c_int(12500)
    events_inisamp = ctypes.c_int(0)
    sta = ctypes.c_int(102)
    lta= ctypes.c_int(2040)
    rate = ctypes.c_float(3.)
    
    dll=ctypes.CDLL("Threshold_and_STALTA.dll")
    C_Stalta=dll.Threshold_and_STALTA
    C_Stalta.restype = ctypes.c_int
    
    trig = C_Stalta(num_samp, num_chan, pointet_samp_amp, ctypes.pointer(pick_time_P), min_trig_channel, min_trig_window, ctypes.byref(events_inisamp), sta, lta, rate)
    pick_P = np.array(pick_time_P)
    pic = np.zeros((channel,2))
    pic[:,0]=pick_P
    return trig, pic


def STALTA( wav,sta,lta,rate ):
# STA/LTA 触发算法，采用RMS计算
# wav 单通道波形序列；sta 短时窗长度；lta 长时窗长度；rate STA/LTA 比率，触发阈值
    sta=int(sta)
    lta=int(lta)
    wavlen=len(wav);
    Rt=np.zeros((wavlen));
    pickP=0
    proc_wav=wav**2
    LTAt=np.sum(proc_wav[0:lta]);
    STAt=np.sum(proc_wav[lta-sta:lta]);
    Rt[lta-1]=math.sqrt(STAt/sta)/math.sqrt(LTAt/lta)
    for i in range(lta,wavlen):
        LTAt=LTAt+proc_wav[i]-proc_wav[i-lta]
        STAt=STAt+proc_wav[i]-proc_wav[i-sta]
        Rt[i]=math.sqrt(STAt/sta)/math.sqrt(LTAt/lta)
        if Rt[i]>=rate:
            pickP=i
            break
#        i+=1 #加快搜索速度
    return pickP

def trig_mult_channel(wav,sample_rate):
# 通过多通道满足触发条件和窗口范围，来判断是否为微震
# trig_channel 多少个以上通道满足触发条件 ################### 目前仅统计P波
# trig_window 多通道满足触发条件的到时区间（窗口范围）
# countP 波形满足触发条件的通道计数；
# pic 波形各通道到时
    min_trig_channel=4
    min_trig_window=2000
    global samplerate
    
#    trig_window = cal_trig_window(sensor[:,1:4])# 批量处理暂时关闭 ####################################
    pic = STALTA_proc(wav)
    countP= np.count_nonzero(pic[:,0])
    channel=wav.shape[0]
    if countP < min_trig_channel:
        return False, pic
    else:
        sortpicP = np.sort(pic[:,0])
        ordnum = channel-countP
        tmp_window=999999
        for i in range(ordnum, (channel-min_trig_channel+1)):
            if sortpicP[min_trig_channel+i-1]-sortpicP[i] < tmp_window:
                tmp_window = sortpicP[min_trig_channel+i-1]-sortpicP[i]

        if tmp_window <= min_trig_window:
#            print(pic)
#            tf_predict.tf_proc(samplerate, wav, pic)
            return True, pic
        else:
            return False, pic

def STALTA_proc(wav):
    sta=102# 主频率的倒数
    lta=sta*20
    rate=2.5

    channel=wav.shape[0]
    pic=np.zeros((channel,2))
    for j in range(channel):
        pic[j][0]=STALTA(wav[j,:],sta,lta,rate)
    return pic

def cal_trig_window(sens_coord):
# 计算窗口大小，需要提前给出samplerate
    channel=sens_coord.shape[0]
    Max_Radius=0
    for i in range(channel):
        for j in range(i, channel):
            Radius=math.sqrt((sens_coord[i,0]-sens_coord[j,0])**2+(sens_coord[i,1]-sens_coord[j,1])**2+(sens_coord[i,2]-sens_coord[j,2])**2)
            if Max_Radius<Radius:
                Max_Radius = Radius
    vp=5000
    return 1.25*Max_Radius/vp*samplerate