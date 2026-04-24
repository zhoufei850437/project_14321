# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 17:38:56 2020

@author: Administrator
"""
import numpy as np
from scipy import integrate, signal
import math
# import matplotlib.pyplot as plt
import ctypes
###import trigger
pi=math.pi

def CDLL_Source_Parameters(wav, sens_pick, sens_coord, loc_coord, theo_time, samplerate, vp, vs, 
                max_freq = 2000, sensitivity = 1, shear_modu = 30, p_atten = 200, s_atten = 150, rock_dens = 2700):

    channel=wav.shape[0]
    sanple_point=wav.shape[1]
    num_chan = ctypes.c_int(channel)
    num_samp = ctypes.c_int(sanple_point)
    
    wav_float=wav.astype(np.float32)
    samp_amp=( (ctypes.c_float * sanple_point) * channel) (*np.ctypeslib.as_ctypes(wav_float)) 
    # for i in range(channel):
    #     samp_amp[i] = np.ctypeslib.as_ctypes(wav_float[i])
    pointet_samp_amp = (ctypes.POINTER(ctypes.c_float)* sanple_point) (* samp_amp)
    
    sens_pick=sens_pick.astype(np.float32)
    input_sens_pick = ( (ctypes.c_float * 2) * channel) (*np.ctypeslib.as_ctypes(sens_pick)) #((1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.))
    # for i in range(channel):
    #     input_sens_pick[i] = np.ctypeslib.as_ctypes(sens_pick[i])
    
    input_sens_coord = ( (ctypes.c_double * 3) * channel) () #    ((0., 0., 0.), (0., 0., 1000.), (0., 1000., 0.), (0., 1000., 1000.), (1000., 0., 0.), (1000., 0., 1000.), (1000., 1000., 0.), (1000., 1000., 1000.))
    for i in range(channel):
        input_sens_coord[i] = np.ctypeslib.as_ctypes(sens_coord[i])
        
    input_loc_coord = (ctypes.c_double * 3)(*np.ctypeslib.as_ctypes(loc_coord))
    theo_time = theo_time.astype(np.float32)
    input_theo_time = ((ctypes.c_float * 2) * channel)(*np.ctypeslib.as_ctypes(theo_time))
    input_vp = ctypes.c_float(vp)
    input_vs = ctypes.c_float(vs)
    input_samplerate = ctypes.c_float(samplerate)
    input_max_freq = ctypes.c_float(max_freq)
    sensit_arr = np.zeros(channel)
    sensit_arr[:] = sensitivity
    input_sensit_arr = (ctypes.c_float * channel)(*np.ctypeslib.as_ctypes(sensit_arr))
    input_shear_modu = ctypes.c_float(shear_modu)
    input_p_atten = ctypes.c_float(p_atten)
    input_s_atten = ctypes.c_float(s_atten)
    input_rock_dens = ctypes.c_float(rock_dens)
    
    seis_mom = ctypes.c_float()
    mom_mag = ctypes.c_float()
    local_mag = ctypes.c_float()
    energy_relea = ctypes.c_float()
    source_rad = ctypes.c_float()
    corner_fp = ctypes.c_float()
    corner_fs = ctypes.c_float()
    slip_dist = ctypes.c_float()
    appa_str = ctypes.c_float()
    appa_vol = ctypes.c_float()
    stat_strdp = ctypes.c_float()
    dyna_strdp = ctypes.c_float()
    es_ep = ctypes.c_float()
    
    dll=ctypes.CDLL("Source_Parameters.dll")
    source_cal=dll.Source_Parameters
    source_cal( num_samp, num_chan, pointet_samp_amp, input_sens_pick, input_sens_coord,  input_loc_coord, input_theo_time,
		input_vp, input_vs, input_samplerate, input_max_freq, input_sensit_arr, input_shear_modu, input_p_atten, input_s_atten, input_rock_dens,
		ctypes.byref(seis_mom), ctypes.byref(mom_mag), ctypes.byref(local_mag), ctypes.byref(energy_relea), ctypes.byref(source_rad), ctypes.byref(corner_fp), ctypes.byref(corner_fs),
		ctypes.byref(slip_dist), ctypes.byref(appa_str), ctypes.byref(appa_vol), ctypes.byref(stat_strdp), ctypes.byref(dyna_strdp), ctypes.byref(es_ep))

    return [mom_mag.value, seis_mom.value, source_rad.value, energy_relea.value, es_ep.value, stat_strdp.value]

def wave_filt(wav):
#    lowband=50# 2*截止频率/采样频率
#    highband=400
#    b, a = signal.butter(4, [lowband,highband], 'bandpass',fs=32000/2)
#    wav = signal.filtfilt(b, a, wav)
    
    fs = 128000  # 采样频率
    freq = 210  # 陷波频率
    quality = 1.0 # Quality factor, 越大则陷波滤波器的带宽越窄
    nyq = 0.5 * fs
    normal_cutoff = freq / nyq
#    b, a = signal.butter(3, normal_cutoff, btype='low', analog=False)
    b, a = signal.iirnotch(freq, quality, fs)
    wav = signal.lfilter(b, a, wav)

    return wav


def wav_integral(wav):

    
    accl=wav[:]
    # lowband=2*50/10000# 2*截止频率/采样频率
    # highband=2*2500/10000
    # b, a = signal.butter(8, [lowband,highband], 'bandpass')
    # xses = signal.filtfilt(b, a, xses)
    accl=signal.detrend(accl)#去除趋势
    
    velo = integrate.cumulative_trapezoid(accl,dx=0.00003125)    # cumtrapz
    velo = wave_filt(velo)
    velo=signal.detrend(velo)#去除趋势
    
    disp = integrate.cumulative_trapezoid(velo,dx=0.00003125)    # cumtrapz
    # lowband=2.0*50/10000# 2*截止频率/采样频率
    # highband=2.0*2500/10000
    # b, a = signal.butter(8, [lowband,highband], 'bandpass')
    # zses = signal.filtfilt(b, a, zses)
    # zses=signal.detrend(zses, axis=-1, type='constant', bp=0)#去除趋势
# 积分波形显示
    # pldata=Series(velo); 
    # pldata.plot(style='-',linewidth=0.2)
    # plt.show()
    return velo, disp

def source_para( wav, sens_pick, sens_coord, loc_coord, theo_time, samplerate, vp, vs, 
                max_freq = 2000, sensitivity = 1, shear_modu = 30, p_atten = 200, s_atten = 150, rock_dens = 2700):
    avg_Fc_P=0
    avg_Fc_S=0
    avg_Omega_P=0
    avg_Omega_S=0
    avg_SeisMom=0
    avg_MomMag=-9.9
    avg_Energy=0
    avg_r0=0
    avg_EsEp=0
    avg_StatStrDp=0
    fc=250; ####################################################################################待改，影响SV2,SD2计算长度

    channel=wav.shape[0]

#    loc_coord, loc_time, loc_resid, theory_P, theory_S=location.CDLL_Simplex_PS (channel, sens_pick, sens_coord, vp, vs)
    wav_len=wav.shape[1];
    theory_t_smp=theo_time*samplerate#理论S波到时
    P_count=0
    
    Gain=1
    wav=wav/Gain/sensitivity
    for i in range(channel):
                
        Radius=math.sqrt((sens_coord[i,0]-loc_coord[0])**2+(sens_coord[i,1]-loc_coord[1])**2+(sens_coord[i,2]-loc_coord[2])**2);#传感器距离
        if sens_pick[i,0]>0:

##########################待增加else，没有拾取结果的以理论到时为准
            if sens_pick[i,1]>0:
                theory_t_smp[i][1]=sens_pick[i,1]*samplerate
            P_len = 15/fc*samplerate;
            pick_P=sens_pick[i,0]*samplerate
            P_end = theory_t_smp[i][1] if pick_P+P_len > theory_t_smp[i][1] else pick_P+P_len
#            print(theory_t_smp[i][1])
#            P_len = P_end - pick_P
     ###       trig_wave=trigger.recursive_sta_lta_py(wav[i], 2080, 3840)
     ###       trigoff_smp=np.argmax(trig_wave[int(pick_P):]<0.5)
     ###       print('S-end',trigoff_smp,theory_t_smp[i][1])
     ###    S_end = trigoff_smp if theory_t_smp[i][1]+P_len*2 < trigoff_smp else theory_t_smp[i][1]+P_len*2

            S_end =  theory_t_smp[i][1]+2.* P_len
            
            S_end = wav_len if S_end > wav_len else S_end
           # S_end = wav_len if theory_t_smp[i][1]+P_len*2 > wav_len else theory_t_smp[i][1]+P_len*2
            
            Velo, Disp = wav_integral(wav[i,:]);
            # pldata=Series(wav[i,:]); 
            # pldata.plot(style='-',linewidth=0.2)
            # plt.show()
#            print(pick_P,P_end,theory_S[i],S_end)
            S_V2_P=2*sum(Velo[int(pick_P):int(P_end)]**2)/samplerate;#p sv2
            S_D2_P=2*sum(Disp[int(pick_P):int(P_end)]**2)/samplerate;
            S_V2_S=2*sum(Velo[int(theory_t_smp[i][1]):int(S_end)]**2)/samplerate;#s sv2
            S_D2_S=2*sum(Disp[int(theory_t_smp[i][1]):int(S_end)]**2)/samplerate;

            if S_D2_P==0 or S_D2_S==0:
                continue
            
            P_count+=1
            # print(Velo)
            # print(Disp)
#            print(S_V2_P,S_D2_P,S_V2_S,S_D2_S)
            Fc_P=math.sqrt(S_V2_P/S_D2_P)/(2*pi); 
            Fc_S=math.sqrt(S_V2_S/S_D2_S)/(2*pi); 
                        
            e_Qp=np.exp(-math.pi*fc*Radius/vp/p_atten)                        
            e_Qs=np.exp(-math.pi*fc*Radius/vs/s_atten)
            Omega_P = 2*math.pow(S_D2_P, 0.75)/math.pow(S_V2_P,0.25)#
            Omega_S = 2*math.pow(S_D2_S, 0.75)/math.pow(S_V2_S,0.25)#
            SeisMom=(4*pi*2700*vp**3*Radius*Omega_P/0.52/e_Qp+4*pi*2700*vs**3*Radius*Omega_S/0.63/e_Qs);#地震矩,取平均 ##########################为何系数用2呢？公式给的系数是4
            if SeisMom<=0:
                SeisMom=0.0000001
            MomMag=2/3*math.log10(SeisMom)-6.1;#矩震级
#            print(vp,Radius,S_V2_P,S_V2_S)
            Energy=4*pi*2700*vp*Radius**2*S_V2_P/e_Qp+4*pi*2700*vs*Radius**2*S_V2_S/e_Qs#能量，取叠加    
            r0=(2.01*vp/Fc_P+1.32*vs/Fc_S)/4/pi;#破裂面半径
            EsEp=vs*S_V2_S/(vp*S_V2_P);#Es/Ep
            StatStrDp=7*SeisMom/16/r0**3;#静态应力降
            
            avg_Fc_P+=Fc_P
            avg_Fc_S+=Fc_S
            avg_Omega_P+=Omega_P
            avg_Omega_S+=Omega_S
            avg_SeisMom+=SeisMom
            avg_MomMag+=MomMag
            avg_Energy+=Energy
            avg_r0+=r0
            avg_EsEp+=EsEp
            avg_StatStrDp+=StatStrDp
    
    
    if P_count==0:
        return [avg_MomMag, avg_SeisMom, avg_r0, avg_Energy, avg_EsEp, avg_StatStrDp]
    avg_Fc_P/=P_count
    avg_Fc_S/=P_count
    avg_Omega_P/=P_count
    avg_Omega_S/=P_count
    avg_SeisMom/=P_count
    avg_MomMag/=P_count
    avg_Energy/=P_count
    avg_r0/=P_count
    avg_EsEp/=P_count
    avg_StatStrDp/=P_count

#    loc_resid = time_residual * vp
    
    return [avg_MomMag, avg_SeisMom, avg_r0, avg_Energy, avg_EsEp, avg_StatStrDp]


def main():
    np.random.seed(10)
    wav=np.random.rand(8,25600)
    sens_pick=np.array([ [ 0.1, 0 ],[ 0.2, 0 ],[ 0.3, 0 ],[ 0.4, 0 ],[ 0.5, 0 ],[ 0.6, 0 ],[ 0.7, 0 ],[ 0.8, 0 ] ])
    sens_coord=np.array([ [ 0.,0.,0. ],[ 0.,0.,1000. ],[ 0.,1000.,0. ],[ 0.,1000.,1000. ],[ 1000.,0.,0. ],[ 1000.,0.,1000. ],[ 1000.,1000.,0. ],[ 1000.,1000.,1000. ] ])
    loc_coord=np.array([500,500,500])
    theo_time=np.array([ [ 0.3, 0.6 ],[ 0.4, 0.7 ],[ 0.3, 0.6 ],[ 0.4, 0.7 ],[ 0.3, 0.6 ],[ 0.4, 0.7 ],[ 0.3, 0.6 ],[ 0.4, 0.7 ] ])
#    theo_time=np.array([ [ 733.6616, 735.6596 ],[ 735.5962, 738.4232 ],[ 729.4112, 729.5875 ],[ 732.12634, 733.4663 ],[ 730.9655, 731.808 ],[ 733.45667, 735.36676 ],[ 732.7691, 734.3845 ],[ 732.45654, 733.938 ] ])

    samplerate=25600
    vp=4400
    vs=2800
    
    # theo_time=theo_time/samplerate
#    cal_source=CDLL_Source_Parameters( wav, sens_pick, sens_coord, loc_coord, theo_time, samplerate, vp, vs,p_atten=200,s_atten=150)
    cal_source=source_para( wav, sens_pick, sens_coord, loc_coord, theo_time, samplerate, vp, vs)    
    # CDLL_Source_Parameters  source_para
    print(cal_source)    
    
if __name__ == '__main__':
    main()
    
    
    