# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 14:05:03 2020

@author: Administrator

2021/7/20 TXT波形暂未考虑灵敏度，待修改
"""

import os
import numpy as np
import struct 
import STALTA
import source
import csv
import time
import location
#from pandas import read_csv, DataFrame
class seismic_event:
    def __init__(self):
        self.wave_data=None
        self.sample_rate=0
#        self.sensor=[]
        self.pick=None
        self.theory_time=None
        self.loc_coord=np.zeros(3)
        self.relative_loc=np.zeros(3)
        self.loc_resid=0
        self.loc_time=0
        self.mom_mag=-9.9
        self.seis_mom=0
        self.source_rad=0
        self.energy_relea=0
        self.es_ep=0
        self.stat_strdp=0
        self.is_operated=0
        self.seistype=0
        self.is_readsensor=0
        self.is_sgy2=False
    def initial_seismic_event(self, wave):
        self.wave_data = wave
        self.channel = wave.shape[0]
        self.wave_len = wave.shape[1]
        
    def Pick_Arrival(self):
        isSeis, pick = STALTA.CDLL_Threshold_and_STALTA(self.wave_data)
        self.pick = pick / self.sample_rate
        return isSeis
        
    def Locate(self, locate_algorithm = None):
        
#        if locate_algorithm=='单纯形法':
        if locate_algorithm=='粒子群法':
            print(self.channel, self.pick, self.sens_coord, self.vp, self.vs)
            loc, loc_time, loc_resid, theory_time = location.pso_location ( self.channel, self.pick, self.sens_coord, self.vp, self.vs)
            print("loc=",loc)
        elif locate_algorithm=='单纯形法DLL':
            loc, loc_time, loc_resid, theory_time = location.CDLL_Simplex_PS ( self.channel, self.pick, self.sens_coord, self.vp, self.vs)
        else:
#            print(self.channel,self.pick, self.sens_coord, self.vp, self.vs)
            loc, loc_time, loc_resid, theory_time = location.location ( self.channel, self.pick, self.sens_coord, self.vp, self.vs)
            print("loc=",loc)
                
        self.loc_coord = loc
        self.loc_time = loc_time
        self.loc_resid = loc_resid
        self.theory_time = theory_time #########################################################################
        self.relative_loc=location.Rotation_RelativeLoc(loc)

#        print(loc, loc_time, loc_resid, theory_time)
        # print(theory_time)
#                max_freq, sensitivity, shear_modu, p_atten, s_atten, rock_dens )
        self.Source_Para()
    
    def Source_Para(self):
#        source_out = source.CDLL_Source_Parameters(self.wave_data, self.pick, self.sens_coord, self.loc_coord, self.theory_time, self.sample_rate, self.vp, self.vs, sensitivity=self.sensitivity)
        source_out = source.source_para(self.wave_data, self.pick, self.sens_coord, self.loc_coord, self.theory_time, self.sample_rate, self.vp, self.vs, sensitivity=self.sensitivity, p_atten=self.qp, s_atten=self.qs)

#  source_para() return [avg_MomMag, avg_SeisMom, avg_r0, avg_Energy, avg_EsEp, avg_StatStrDp]
#        print(self.wave_data, self.pick, self.sens_coord, self.loc_coord, self.loc_time, self.theory_time, self.sample_rate, self.vp, self.vs)
        self.mom_mag=source_out[0]
        self.seis_mom=source_out[1]
        self.source_rad=source_out[2]
        self.energy_relea=source_out[3]
        self.es_ep=source_out[4]
        self.stat_strdp=source_out[5]
#        print(source_out)
        print("loc=",self.loc_coord,"energy=",self.energy_relea)

       
def read_txt(path_file):
    print(path_file)
    file = open(path_file)
    
    file_lines = file.readlines()
    numberOfLines = len(file_lines)
    line0 = file_lines[0].strip()
    interval_string=None
    if line0.find('\t')>=0:
        interval_string='\t'
    else:
        interval_string='   '
    channel=line0.count(interval_string)+1
    dataArray = np.zeros((channel, numberOfLines), dtype=np.float32)
    
    index = 0
    for line in file_lines:
        # line = line.strip() # 参数为空时，默认删除开头、结尾处空白符（包括'\n', '\r',  '\t',  ' ')
        # formLine = line.split(interval_string)
        # dataArray[:,index] = formLine[0:8]#行为采样点，列为通道
        dataArray[:,index] = line.strip().split(interval_string)
        index += 1
    file.close()
    return dataArray
    
def ibm_to_ieee_vectorized(ibm_data):
    """
    将 IBM 浮点数数组转换为 IEEE 浮点数数组。
    
    参数:
        ibm_data (numpy.ndarray): 包含 IBM 浮点数的 uint32 数组。
        
    返回:
        numpy.ndarray: 转换后的 IEEE 浮点数数组。
    """
    # 提取符号位
    sign = np.right_shift(ibm_data, 31) & 0x01
    sign = np.where(sign, -1, 1)  # 符号位为 1 表示负数，0 表示正数

    # 提取指数部分
    exponent = np.right_shift(ibm_data, 24) & 0x7F
    exponent = exponent.astype(np.float64) - 64  # 减去偏移量

    # 提取尾数部分
    mantissa = ibm_data & 0x00FFFFFF
    mantissa = mantissa.astype(np.float64) / (2 ** 24)  # 将尾数转换为小数

    # 计算最终值
    value = sign * np.power(16.0, exponent) * mantissa
    
    # exponent = np.right_shift(ibm_data, 24) & 0x7F
    # exponent = (exponent - 64).astype(np.float64)  # 减去偏移量并转换为浮点数
    
    # # 提取尾数部分
    # mantissa = ibm_data & 0x00FFFFFF
    # mantissa = mantissa.astype(np.float64) / (2 ** 24)  # 将尾数转换为小数
    
    # # 计算最终值
    # value = sign * np.power(16.0, exponent) * mantissa
    return value


def read_sgy(path_file):
    seismic=seismic_event()

    # file_fullname = os.path.split(path_file)[1]
    # filename = os.path.splitext(file_fullname)[0]##############################################获取微震时间，待完善
    
    # strptime = time.strptime(filename, '%Y%m%d%H%M%S')
    # timestr = time.strftime('%m-%d-%Y %H:%M:%S', strptime)  
    # seismic.event_time=timestr
    
    f=open(path_file,'rb')
    f.seek(3212)
    seismic.channel = struct.unpack('>h', f.read(2))[0]# 通道数
    f.seek(2,1)
    sample_interval = struct.unpack('>h', f.read(2))[0]# 采样间隔 us
    seismic.sample_rate = 1000000/sample_interval
    seismic.sample_rate = 32000################################################################
#    seismic.sample_rate = struct.unpack('>h', f.read(2))[0]# 采样率 ################################################################
    f.seek(2,1)
    seismic.wave_len = struct.unpack('>H', f.read(2))[0]# 采样点数
    f.seek(2,1)
    isIBM=struct.unpack('>H', f.read(2))[0]
    #seismic.wave_len = struct.unpack('>i', f.read(4))[0]# 采样点数
    #f.seek(3354)
    
    # f.seek(2,1)
    # f.write(struct.unpack('>h', 5))# 采样数据格式
    # f.seek(3254)
    # f.write(struct.unpack('>h', 1))# 测量系统单位
    
    f.seek(3356)
    seismic.ZoneDMin=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域高程最小值
    seismic.ZoneDMax=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域高程最大值
    seismic.ZoneEMin=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域东方向最小值
    seismic.ZoneEMax=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域东方向最大值
    seismic.ZoneNMin=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域北方向最小值
    seismic.ZoneNMax=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域北方向最大值
    seismic.density=struct.unpack('>f', f.read(4))[0]# 岩体密度
    seismic.shear_modu=struct.unpack('>f', f.read(4))[0]# 岩体剪切模量
    seismic.Qp=struct.unpack('>f', f.read(4))[0]# 衰减系数Qp
    seismic.Qs=struct.unpack('>f', f.read(4))[0]# 衰减系数Qs

    
    f.seek(3400)
    seismic.loc_coord[0] = struct.unpack('>i', f.read(4))[0]/100.# x 定位坐标东方向
    seismic.loc_coord[1] = struct.unpack('>i', f.read(4))[0]/100.# y 定位坐标北方向
    seismic.loc_coord[2] = struct.unpack('>i', f.read(4))[0]/100.# 定位高程
    seismic.loc_time = struct.unpack('>f', f.read(4))[0]# 发震时间
    seismic.loc_resid = struct.unpack('>f', f.read(4))[0]# 定位残差
    seismic.energy_relea = struct.unpack('>f', f.read(4))[0]# 能量
    seismic.seis_mom = struct.unpack('>f', f.read(4))[0]# 地震矩
    seismic.mom_mag = struct.unpack('>f', f.read(4))[0]# 矩震级
    f.seek(4,1)
    # f.write(struct.unpack('>f', -9))# 地方震级
    seismic.source_rad = struct.unpack('>f', f.read(4))[0]# 源半径
    f.seek(20,1)    
    # f.write(struct.unpack('>f', 0))# 拐角频率fp
    # f.write(struct.unpack('>f', 0))# 拐角频率fs
    # f.write(struct.unpack('>f', 0))# 滑动距离u
    # f.write(struct.unpack('>f', 0))# 视应力
    # f.write(struct.unpack('>f', 0))# 视体积
    seismic.stat_strdp = struct.unpack('>f', f.read(4))[0]# 静态应力降Ssd
    f.seek(12,1)
    # f.write(struct.unpack('>f', 0))# 动态应力降Dsd
    # f.write(struct.unpack('>f', 0))# 最大质点速度PPV
    # f.write(struct.unpack('>f', 0))# 最大质点加速度PPA
    seismic.es_ep = struct.unpack('>f', f.read(4))[0]# Es/Ep
    
    f.seek(3496)
    seismic.seistype = struct.unpack('>b', f.read(1))[0]# 手动标记的事件类型
    f.seek(3499)
    seismic.is_operated = struct.unpack('>b', f.read(1))[0]
    if seismic.is_operated==0:
        seismic.is_operated=1
    # f.write(struct.unpack('>h', 256))# SEGY版本号
    # f.write(struct.unpack('>h', 1))# 固定长度标志
    f.seek(3600)
    
    seismic.sens_coord = np.zeros((seismic.channel,3))
    
    pick = np.zeros((seismic.channel,2))
    theory_time = np.zeros((seismic.channel,2))
    all_bytes = bytearray()
    for i in range(seismic.channel):
        f.seek(20,1)
        seismic.zone=struct.unpack('>i', f.read(4))[0]# 区域编号

        # f.seek(4,1)
        # f.write(struct.unpack('>i', i+1))# 通道顺序号
        # f.seek(4,1)
        # f.write(struct.unpack('>i', i+1))# 原始记录通道号
        # f.seek(4,1)
        # f.write(struct.unpack('>i', 0))# 区域编号
        # f.write(struct.unpack('>i', i+1))# 区域内序号
        # f.seek(12,1)
        f.seek(16,1)
        sens_coord_z = struct.unpack('>i', f.read(4))[0]# 检波器高程
        f.seek(24,1)
        zoom_z = struct.unpack('>h', f.read(2))[0]# 高程因子
        zoom_xy = struct.unpack('>h', f.read(2))[0]# 坐标因子
        f.seek(8,1)
        sens_coord_x = struct.unpack('>i', f.read(4))[0]# 检波器坐标X
        sens_coord_y = struct.unpack('>i', f.read(4))[0]# 检波器坐标Y
#        print("channel",i,sens_coord_x,sens_coord_y,sens_coord_z)
        seismic.sens_coord[i,2] = sens_coord_z / 100.
        seismic.sens_coord[i,0] = sens_coord_x / 100.
        seismic.sens_coord[i,1] = sens_coord_y / 100. 
        # if zoom_z>0:
        #     seismic.sens_coord[i,2] = sens_coord_z*float(zoom_z)
        # elif zoom_z<0:
        #     seismic.sens_coord[i,2] = -sens_coord_z/float(zoom_z)
        # else:
        #     seismic.sens_coord[i,2] = sens_coord_z
        # if zoom_xy>0:
        #     seismic.sens_coord[i,0] = sens_coord_x*float(zoom_xy)
        #     seismic.sens_coord[i,1] = sens_coord_y*float(zoom_xy)            
        # elif zoom_xy<0:
        #     seismic.sens_coord[i,0] = -sens_coord_x/float(zoom_xy)            
        #     seismic.sens_coord[i,1] = -sens_coord_y/float(zoom_xy)  
        # else:
        #     seismic.sens_coord[i,0] = sens_coord_x           
        #     seismic.sens_coord[i,1] = sens_coord_y
        # f.write(struct.unpack('>h', 1))# 坐标单位
#        print(zoom_z,zoom_xy)
        f.seek(2,1)
        seismic.vs = struct.unpack('>h', f.read(2))[0]# S波速度
        seismic.vp = struct.unpack('>h', f.read(2))[0]# P波速度
        pick[i][0] = struct.unpack('>H', f.read(2))[0]# 自动拾取P波到时
        pick[i][1] = struct.unpack('>H', f.read(2))[0]# 自动拾取S波到时
        manual_pickp = struct.unpack('>H', f.read(2))[0]# 手动拾取P波到时
        manual_picks = struct.unpack('>H', f.read(2))[0]# 手动拾取S波到时
        if seismic.is_operated==2:
            pick[i][0] = manual_pickp
            pick[i][1] = manual_picks     
        f.seek(2,1)
        theory_time[i][0] = struct.unpack('>H', f.read(2))[0]# 理论P波到时
        theory_time[i][1] = struct.unpack('>H', f.read(2))[0]# 理论S波到时
        f.seek(6,1)
        # f.write(struct.unpack('>H', sample_point))# 采样点数
        # f.write(struct.unpack('>h', 39))# 采样间隔 us
        # f.write(struct.unpack('>h', 2))# 增益数据类型
        # f.write(struct.unpack('>h', 0))# 增益
        # f.seek(34,1)
        f.seek(42,1)
        tmptime0 = struct.unpack('>h', f.read(2))[0]# 年
        tmptime1 = struct.unpack('>h', f.read(2))[0]# 日
        tmptime2 = struct.unpack('>h', f.read(2))[0]# 时
        tmptime3 = struct.unpack('>h', f.read(2))[0]# 分
        tmptime4 = struct.unpack('>h', f.read(2))[0]# 秒
#        print(tmptime0,tmptime1,tmptime2,tmptime3,tmptime4)
        # f.write(struct.unpack('>h', 1))# 时间基准码
        f.seek(36,1)
        # f.seek(46,1)
        # f.write(struct.unpack('>h', 2))# 采样值单位
        f.seek(2,1)
        sensi_index_mani = struct.unpack('>i', f.read(4))[0]# 灵敏度倒数————尾数部分
        sensi_index_pow = struct.unpack('>h', f.read(2))[0]# 灵敏度倒数————指数部分
        seismic.sensitivity = 1.#131072.  8000 ###################       1
        # f.write(struct.unpack('>h', 7))# 物理单位
        # f.write(struct.unpack('>h', 1))# 设备号
        # f.write(struct.unpack('>h', -25))# 时间因子
        # f.seek(24,1)
        f.seek(30,1)
        
        all_bytes.extend(f.read(4 * seismic.wave_len)) # 每个 IBM 浮点数占 4 字节
#        seismic.wave_data[i]=source.wave_filt(seismic.wave_data[i])#################################
#        seismic.wave_data[i]=source.integrate_velo(seismic.wave_data[i])
        seismic.pick = pick / seismic.sample_rate
        seismic.theory_time = theory_time / seismic.sample_rate
    
    if isIBM:
        # 如果是 IBM 浮点数，先读取为 uint32 数组
        all_data = np.frombuffer(all_bytes, dtype='>u4')  # 大端 32 位无符号整数
        # 批量转换为 IEEE 浮点数
        all_data = ibm_to_ieee_vectorized(all_data)
    else:
        # 如果是 IEEE 浮点数，直接读取为 float32 数组
        all_data = np.frombuffer(all_bytes, dtype='>f4')  # 大端 float32

    # 将数据 reshape 为 (channel, wave_len) 的形状
    seismic.wave_data = all_data.reshape((seismic.channel, seismic.wave_len))

#    print(seismic.wave_data)

#        print(seismic.wave_data[i])

    f.close()
#    print(seismic.sens_coord)
#    print(seismic.loc_coord)
    
    
    readtime=str(tmptime0)+'-'+str(tmptime1)+' '+str(tmptime2)+':'+str(tmptime3)+':'+str(tmptime4)
    # strptime = time.strptime(readtime, '%Y-%j %H:%M:%S')
    # timestr = time.strftime('%m-%d-%Y %H:%M:%S', strptime)  
    # seismic.event_time=timestr
    seismic.sensitivity=1 #########################################################################
    seismic.qp=150 ################################################################
    seismic.qs=120 ################################################################
#    print(seismic.sens_coord)
    return seismic
    
def read_sgy2(path_file):
    seismic=seismic_event()

    # file_fullname = os.path.split(path_file)[1]
    # filename = os.path.splitext(file_fullname)[0]##############################################获取微震时间，待完善
    
    # strptime = time.strptime(filename, '%Y%m%d%H%M%S')
    # timestr = time.strftime('%m-%d-%Y %H:%M:%S', strptime)  
    # seismic.event_time=timestr
    
    f=open(path_file,'rb')
    f.seek(3212)
    seismic.channel = struct.unpack('>h', f.read(2))[0]# 通道数
    f.seek(2,1)
    sample_interval = struct.unpack('>h', f.read(2))[0]# 采样间隔 us
    seismic.sample_rate = 1000000/sample_interval
    seismic.sample_rate = 32000################################################################
#    seismic.sample_rate = struct.unpack('>h', f.read(2))[0]# 采样率 ################################################################
    f.seek(2,1)
    #seismic.wave_len = struct.unpack('>H', f.read(2))[0]# 采样点数
    seismic.wave_len = struct.unpack('>i', f.read(4))[0]# 采样点数
    f.seek(3354)
    
    # f.seek(2,1)
    # f.write(struct.unpack('>h', 5))# 采样数据格式
    # f.seek(3254)
    # f.write(struct.unpack('>h', 1))# 测量系统单位
    
    #f.seek(3356)
    seismic.ZoneDMin=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域高程最小值
    seismic.ZoneDMax=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域高程最大值
    seismic.ZoneEMin=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域东方向最小值
    seismic.ZoneEMax=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域东方向最大值
    seismic.ZoneNMin=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域北方向最小值
    seismic.ZoneNMax=struct.unpack('>i', f.read(4))[0]/100.0# 监测区域北方向最大值
    seismic.density=struct.unpack('>f', f.read(4))[0]# 岩体密度
    seismic.shear_modu=struct.unpack('>f', f.read(4))[0]# 岩体剪切模量
    seismic.Qp=struct.unpack('>f', f.read(4))[0]# 衰减系数Qp
    seismic.Qs=struct.unpack('>f', f.read(4))[0]# 衰减系数Qs

    
    f.seek(3400)
    seismic.loc_coord[0] = struct.unpack('>i', f.read(4))[0]/100.# x 定位坐标东方向
    seismic.loc_coord[1] = struct.unpack('>i', f.read(4))[0]/100.# y 定位坐标北方向
    seismic.loc_coord[2] = struct.unpack('>i', f.read(4))[0]/100.# 定位高程
    seismic.loc_time = struct.unpack('>f', f.read(4))[0]# 发震时间
    seismic.loc_resid = struct.unpack('>f', f.read(4))[0]# 定位残差
    seismic.energy_relea = struct.unpack('>f', f.read(4))[0]# 能量
    seismic.seis_mom = struct.unpack('>f', f.read(4))[0]# 地震矩
    seismic.mom_mag = struct.unpack('>f', f.read(4))[0]# 矩震级
    f.seek(4,1)
    # f.write(struct.unpack('>f', -9))# 地方震级
    seismic.source_rad = struct.unpack('>f', f.read(4))[0]# 源半径
    f.seek(20,1)    
    # f.write(struct.unpack('>f', 0))# 拐角频率fp
    # f.write(struct.unpack('>f', 0))# 拐角频率fs
    # f.write(struct.unpack('>f', 0))# 滑动距离u
    # f.write(struct.unpack('>f', 0))# 视应力
    # f.write(struct.unpack('>f', 0))# 视体积
    seismic.stat_strdp = struct.unpack('>f', f.read(4))[0]# 静态应力降Ssd
    f.seek(12,1)
    # f.write(struct.unpack('>f', 0))# 动态应力降Dsd
    # f.write(struct.unpack('>f', 0))# 最大质点速度PPV
    # f.write(struct.unpack('>f', 0))# 最大质点加速度PPA
    seismic.es_ep = struct.unpack('>f', f.read(4))[0]# Es/Ep
    
    f.seek(3496)
    seismic.seistype = struct.unpack('>b', f.read(1))[0]# 手动标记的事件类型
    f.seek(3499)
    seismic.is_operated = struct.unpack('>b', f.read(1))[0]
    if seismic.is_operated==0:
        seismic.is_operated=1
    # f.write(struct.unpack('>h', 256))# SEGY版本号
    # f.write(struct.unpack('>h', 1))# 固定长度标志
    f.seek(3600)
    
    seismic.sens_coord = np.zeros((seismic.channel,3))
    
    pick = np.zeros((seismic.channel,2))
    theory_time = np.zeros((seismic.channel,2))

    seismic.wave_data = np.zeros((seismic.channel, seismic.wave_len), dtype=np.float32);
    for i in range(seismic.channel):
        f.seek(20,1)
        seismic.zone=struct.unpack('>i', f.read(4))[0]# 区域编号

        # f.seek(4,1)
        # f.write(struct.unpack('>i', i+1))# 通道顺序号
        # f.seek(4,1)
        # f.write(struct.unpack('>i', i+1))# 原始记录通道号
        # f.seek(4,1)
        # f.write(struct.unpack('>i', 0))# 区域编号
        # f.write(struct.unpack('>i', i+1))# 区域内序号
        # f.seek(12,1)
        f.seek(16,1)
        sens_coord_z = struct.unpack('>i', f.read(4))[0]# 检波器高程
        f.seek(24,1)
        zoom_z = struct.unpack('>h', f.read(2))[0]# 高程因子
        zoom_xy = struct.unpack('>h', f.read(2))[0]# 坐标因子
        f.seek(8,1)
        sens_coord_x = struct.unpack('>i', f.read(4))[0]# 检波器坐标X
        sens_coord_y = struct.unpack('>i', f.read(4))[0]# 检波器坐标Y
        if zoom_z>0:
            seismic.sens_coord[i,2] = sens_coord_z*float(zoom_z)
        elif zoom_z<0:
            seismic.sens_coord[i,2] = -sens_coord_z/float(zoom_z)
        else:
            seismic.sens_coord[i,2] = sens_coord_z
        if zoom_xy>0:
            seismic.sens_coord[i,0] = sens_coord_x*float(zoom_xy)
            seismic.sens_coord[i,1] = sens_coord_y*float(zoom_xy)            
        elif zoom_xy<0:
            seismic.sens_coord[i,0] = -sens_coord_x/float(zoom_xy)            
            seismic.sens_coord[i,1] = -sens_coord_y/float(zoom_xy)  
        else:
            seismic.sens_coord[i,0] = sens_coord_x           
            seismic.sens_coord[i,1] = sens_coord_y
            
        # f.write(struct.unpack('>h', 1))# 坐标单位
        f.seek(2,1)
        seismic.vs = struct.unpack('>h', f.read(2))[0]# S波速度
        seismic.vp = struct.unpack('>h', f.read(2))[0]# P波速度
        pick[i][0] = struct.unpack('>i', f.read(4))[0]# 自动拾取P波到时
        pick[i][1] = struct.unpack('>i', f.read(4))[0]# 自动拾取S波到时
        manual_pickp = struct.unpack('>i', f.read(4))[0]# 手动拾取P波到时
        manual_picks = struct.unpack('>i', f.read(4))[0]# 手动拾取S波到时
        if seismic.is_operated==2:
            pick[i][0] = manual_pickp
            pick[i][1] = manual_picks     
        theory_time[i][0] = struct.unpack('>i', f.read(4))[0]# 理论P波到时
        theory_time[i][1] = struct.unpack('>i', f.read(4))[0]# 理论S波到时
        f.seek(38,1)

        # f.write(struct.unpack('>H', sample_point))# 采样点数
        # f.write(struct.unpack('>h', 39))# 采样间隔 us
        # f.write(struct.unpack('>h', 2))# 增益数据类型
        # f.write(struct.unpack('>h', 0))# 增益
        # f.seek(34,1)

        tmptime0 = struct.unpack('>h', f.read(2))[0]# 年
        tmptime1 = struct.unpack('>h', f.read(2))[0]# 日
        tmptime2 = struct.unpack('>h', f.read(2))[0]# 时
        tmptime3 = struct.unpack('>h', f.read(2))[0]# 分
        tmptime4 = struct.unpack('>h', f.read(2))[0]# 秒
#        print(tmptime0,tmptime1,tmptime2,tmptime3,tmptime4)
        # f.write(struct.unpack('>h', 1))# 时间基准码
        f.seek(36,1)
        # f.seek(46,1)
        # f.write(struct.unpack('>h', 2))# 采样值单位
        f.seek(2,1)
        sensi_index_mani = struct.unpack('>i', f.read(4))[0]# 灵敏度倒数————尾数部分
        sensi_index_pow = struct.unpack('>h', f.read(2))[0]# 灵敏度倒数————指数部分
        seismic.sensitivity = 1
        # f.write(struct.unpack('>h', 7))# 物理单位
        # f.write(struct.unpack('>h', 1))# 设备号
        # f.write(struct.unpack('>h', -25))# 时间因子
        # f.seek(24,1)
        f.seek(30,1)
        
        for j in range(seismic.wave_len):
            seismic.wave_data[i,j] = struct.unpack('>f', f.read(4))[0]/seismic.sensitivity# 信号振幅
#        seismic.wave_data[i]=source.wave_filt(seismic.wave_data[i])#################################
#        seismic.wave_data[i]=source.integrate_velo(seismic.wave_data[i])
        seismic.pick = pick / seismic.sample_rate
        seismic.theory_time = theory_time / seismic.sample_rate

    f.close()
#    print(seismic.sens_coord)
#    print(seismic.loc_coord)
    
    
    readtime=str(tmptime0)+'-'+str(tmptime1)+' '+str(tmptime2)+':'+str(tmptime3)+':'+str(tmptime4)
    strptime = time.strptime(readtime, '%Y-%j %H:%M:%S')
    timestr = time.strftime('%m-%d-%Y %H:%M:%S', strptime)  
    seismic.event_time=timestr
    seismic.sensitivity=1 #########################################################################
    seismic.qp=150 ################################################################
    seismic.qs=120 ################################################################

    return seismic

def read_sensor(path):
    ## 导入传感器、波速、灵敏度、采样率等信息，仅应用于TXT、fos波形文件
    if os.path.exists(path+"/sensor.csv"):
        return gui_read_sensor(path+"/sensor.csv")

def gui_read_sensor(path,seismic):
    sensor=seis_read_sensor(path)
    
    seismic.vp = sensor[0][5]
    seismic.vs = sensor[0][6]
    seismic.sample_rate = sensor[0][7]
    seismic.sens_coord = sensor[:,1:4]
    seismic.sensitivity = sensor[0][9]#单个值而不是数组，这里与上位机软件不同
    return sensor

def seis_read_sensor(path):
    ## 导入传感器、波速、灵敏度、采样率等信息，仅应用于TXT、fos波形文件
    csv_data=[]
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for line in reader:
            for i in range(len(line)):
                try:
                    line[i]=float(line[i])
                except:
                    line[i]=0
            csv_data.append(line)
    f.close()
    sensor = np.array(csv_data)
    sensor[:, [2,1]] = sensor[:, [1,2]]
    return sensor    
    

def gui_open_file(path_file):
    if os.path.splitext(path_file)[1]=='.txt' or os.path.splitext(path_file)[1]=='.fos':
        wav = read_txt(path_file)
        path=os.path.split(path_file)[0]
        sensor = read_sensor(path)
        seismic = txt_seismic_create(path_file,wav,sensor)
        return seismic
    elif os.path.splitext(path_file)[1]=='.sgy':
        seismic = read_sgy(path_file)
        return seismic
    elif os.path.splitext(path_file)[1]=='.sgy2':
        seismic = read_sgy2(path_file)
        seismic.is_sgy2=True
        return seismic
    # for file in os.listdir(path):

def txt_seismic_create(path_file,wav,sensor):
    ## 读取txt，并自动处理————判断是否为微震、自动定位
    seismic=seismic_event()
    seismic.initial_seismic_event(wav)

    seismic.vp = sensor[0][5]
    seismic.vs = sensor[0][6]
    seismic.sample_rate = sensor[0][7]
    seismic.sens_coord = sensor[:,1:4]
    seismic.sensitivity = sensor[0][9]#单个值而不是数组，这里与上位机软件不同
    isSeis = seismic.Pick_Arrival()
    
    seismic.is_operated = 1
    mtime=os.stat(path_file).st_mtime
    mdy = time.strftime('%m-%d-%Y ', time.localtime(mtime))
    file_name=os.path.split(path_file)[1]
    timestr = mdy + os.path.splitext(file_name)[0].replace(".",":")
    seismic.event_time=timestr
    
    if isSeis:
        # sens_pick = np.insert(np.array(seismic.sensor)[:,1:], 3, pick.T, axis=1)
        # print("sens_pick=",sens_pick)

        seismic.Locate()

#        write_sgy(wav,source_out,path, pick, theory_P, theory_S)

    else:
        seismic.theory_time=np.zeros((seismic.channel,2))

        # return source_out
    return seismic

def search_wavefile(mainpath):
    ## 文件批处理
    ## 传入存储的文件list
    
    for path, ds, fs in os.walk(mainpath):
        for file in fs:

#        path = mainpath
#        for file in os.listdir(path):
            if os.path.splitext(file)[1]=='.txt' or os.path.splitext(file)[1]=='.fos':
                print(file)
                path_file = os.path.join(path, file)
                wav = read_txt(path_file)
                seismic = txt_seismic_create(path_file,wav,sensor)
                if seismic.loc_coord[0]:
                    # newname=os.path.splitext(file)[0]+'.fos'####################文件重命名
                    # os.rename(file_path, os.path.join(path, newname))###########文件重命名
    #                write_sgy(wav, source_out, sensor[:,1:4], path, pick, theory_P, theory_S, timestr)
                    seismic.is_operated=0
                    write_sgy(seismic, path)
                    source_out=[seismic.event_time, seismic.loc_coord[0], seismic.loc_coord[1], seismic.loc_coord[2], seismic.loc_time, seismic.loc_resid, seismic.mom_mag, seismic.seis_mom, seismic.source_rad, seismic.energy_relea, seismic.es_ep, seismic.stat_strdp]
    #                source_out.insert(11, timestr)
                    yield source_out
            elif os.path.splitext(file)[1]=='.sgy':
                print(file)
                path_file = os.path.join(path, file)
                seismic=read_sgy(path_file)
                
                seismic.vp = sensor[0][5]
                seismic.vs = sensor[0][6]
                seismic.sample_rate = sensor[0][7]
                seismic.sens_coord = sensor[:,1:4]
                seismic.sensitivity = sensor[0][9]#单个值而不是数组，这里与上位机软件不同
                seismic.ZoneDMin=sensor[0][17]
                seismic.ZoneDMax=sensor[0][18]
                seismic.ZoneEMin=sensor[0][19]
                seismic.ZoneEMax=sensor[0][20]
                seismic.ZoneNMin=sensor[0][21]
                seismic.ZoneNMax=sensor[0][22]
                
                write_sgy(seismic, path)      
                source_out=[seismic.event_time, seismic.loc_coord[0], seismic.loc_coord[1], seismic.loc_coord[2], seismic.loc_time, seismic.loc_resid, seismic.mom_mag, seismic.seis_mom, seismic.source_rad, seismic.energy_relea, seismic.es_ep, seismic.stat_strdp]
                yield source_out
                    
def gui_write_sgy(seismic, filepath, manual_pickp, manual_picks):
    
    
    seismic.pick[:,0] = manual_pickp / seismic.sample_rate
    seismic.pick[:,1] = manual_picks / seismic.sample_rate
    
    write_sgy(seismic, filepath)
#    write_sgy(wav, seismic.source_out, seismic.sens_coord, filepath, pick, seismic.theory_P, seismic.theory_S, seismic.event_time, seismic.is_operated)
    
#def write_sgy(wav, source_out, sensor, path, pick, theory_P, theory_S, event_time, is_operated=0):
def write_sgy(seismic, path):
    pick_point = (seismic.pick * seismic.sample_rate).astype(int)
    point_theory_time = (seismic.theory_time * seismic.sample_rate).astype(int)
    
    if seismic.loc_coord[0]*100 > 2147483647 or seismic.loc_coord[0]*100 < -2147483648:
        seismic.loc_coord[0]=0
    if seismic.loc_coord[1]*100 > 2147483647 or seismic.loc_coord[1]*100 < -2147483648:
        seismic.loc_coord[1]=0
    if seismic.loc_coord[2]*100 > 2147483647 or seismic.loc_coord[2]*100 < -2147483648:
        seismic.loc_coord[2]=0

    strptime=time.strptime(seismic.event_time, '%m-%d-%Y %H:%M:%S')
    timestr = time.strftime('%Y%m%d%H%M%S', strptime)
    if seismic.is_sgy2==False:
    	
    	filename= path + '/' +timestr +'.sgy'
    else:
    	filename= path + '/' +timestr +'.sgy2'
    f=open(filename,'wb+')
    f.seek(3212)
    f.write(struct.pack('>h', seismic.channel))# 通道数
    f.seek(2,1)
    f.write(struct.pack('>h', int(1000000/seismic.sample_rate)))# 采样间隔 us
    f.write(struct.pack('>h', int(seismic.sample_rate)))# 采样率
    if seismic.is_sgy2==False:
    	f.write(struct.pack('>H', seismic.wave_len))# 采样点数
    	f.seek(2,1)
    else:
    	f.write(struct.pack('>i', seismic.wave_len))# 采样点数
    	
    f.write(struct.pack('>h', 5))# 采样数据格式
    f.seek(3254)
    f.write(struct.pack('>h', 1))# 测量系统单位
    
    f.seek(3356)
    f.write(struct.pack('>i', int(seismic.ZoneDMin*100)))# 监测区域高程最小值
    f.write(struct.pack('>i', int(seismic.ZoneDMax*100)))# 监测区域高程最大值
    f.write(struct.pack('>i', int(seismic.ZoneEMin*100)))# 监测区域东方向最小值
    f.write(struct.pack('>i', int(seismic.ZoneEMax*100)))# 监测区域东方向最大值
    f.write(struct.pack('>i', int(seismic.ZoneNMin*100)))# 监测区域北方向最小值
    f.write(struct.pack('>i', int(seismic.ZoneNMax*100)))# 监测区域北方向最大值
    f.write(struct.pack('>f', seismic.density))# 岩体密度
    f.write(struct.pack('>f', seismic.shear_modu))# 岩体剪切模量
    f.write(struct.pack('>f', seismic.Qp))# 衰减系数Qp
    f.write(struct.pack('>f', seismic.Qs))# 衰减系数Qs
    
    f.seek(3400)
    f.write(struct.pack('>i', int(seismic.loc_coord[0]*100)))# 定位坐标东方向
    f.write(struct.pack('>i', int(seismic.loc_coord[1]*100)))# 定位坐标北方向
    f.write(struct.pack('>i', int(seismic.loc_coord[2]*100)))# 定位高程
    f.write(struct.pack('>f', seismic.loc_time))# 发震时间
    f.write(struct.pack('>f', seismic.loc_resid))# 定位残差
    f.write(struct.pack('>f', seismic.energy_relea))# 能量
    f.write(struct.pack('>f', seismic.seis_mom ))# 地震矩
    f.write(struct.pack('>f', seismic.mom_mag))# 矩震级
    f.write(struct.pack('>f', -9.0))# 地方震级
    f.write(struct.pack('>f', seismic.source_rad))# 源半径
    f.write(struct.pack('>f', 0))# 拐角频率fp
    f.write(struct.pack('>f', 0))# 拐角频率fs
    f.write(struct.pack('>f', 0))# 滑动距离u
    f.write(struct.pack('>f', 0))# 视应力
    f.write(struct.pack('>f', 0))# 视体积
    f.write(struct.pack('>f', seismic.stat_strdp))# 静态应力降Ssd
    f.write(struct.pack('>f', 0))# 动态应力降Dsd
    f.write(struct.pack('>f', 0))# 最大质点速度PPV
    f.write(struct.pack('>f', 0))# 最大质点加速度PPA
    f.write(struct.pack('>f', seismic.es_ep))# Es/Ep
    
    f.seek(3496)
    f.write(struct.pack('>b', seismic.seistype))# 手动标记的事件类型
    f.seek(3499)
    f.write(struct.pack('>b', seismic.is_operated))# 操作记录标识
    f.write(struct.pack('>h', 256))# SEGY版本号
    f.write(struct.pack('>h', 1))# 固定长度标志
    f.seek(3600)
    for i in range(seismic.channel):
        f.seek(4,1)
        f.write(struct.pack('>i', i+1))# 通道顺序号
        f.seek(4,1)
        f.write(struct.pack('>i', i+1))# 原始记录通道号
        f.seek(4,1)
        f.write(struct.pack('>i', seismic.zone))# 区域编号
        f.write(struct.pack('>i', i+1))# 区域内序号
        f.seek(12,1)
        f.write(struct.pack('>i', int(seismic.sens_coord[i][2]*100) ))# 检波器高程
        f.seek(24,1)
        f.write(struct.pack('>h', -100))# 高程因子
        f.write(struct.pack('>h', -100))# 坐标因子
        f.seek(8,1)
        f.write(struct.pack('>i', int(seismic.sens_coord[i][0]*100) ))# 检波器坐标X
        f.write(struct.pack('>i', int(seismic.sens_coord[i][1]*100) ))# 检波器坐标Y
        f.write(struct.pack('>h', 1))# 坐标单位
        f.write(struct.pack('>h', int(seismic.vs)))# S波速度
        f.write(struct.pack('>h', int(seismic.vp)))# P波速度

        if seismic.is_sgy2==False:
	        if seismic.is_operated==2:
	            f.seek(4,1)
	            f.write(struct.pack('>H', pick_point[i][0] ))# 手动拾取P波到时
	            f.write(struct.pack('>H', pick_point[i][1] ))# 手动拾取S波到时
	        else:
	            f.write(struct.pack('>H', pick_point[i][0] ))# 自动拾取P波到时
	            f.write(struct.pack('>H', pick_point[i][1] ))# 自动拾取S波到时
	            f.write(struct.pack('>H', 0))# 手动拾取P波到时
	            f.write(struct.pack('>H', 0))# 手动拾取S波到时
	        f.seek(2,1)
	        if point_theory_time[i][0]<65535 and point_theory_time[i][0]>0:
	            f.write(struct.pack('>H', point_theory_time[i][0] ))# 理论P波到时
	        else:
	            f.seek(2,1)
	        if point_theory_time[i][1]<65535 and point_theory_time[i][1]>0:
	            f.write(struct.pack('>H', point_theory_time[i][1] ))# 理论S波到时
	        else:
	            f.seek(2,1)
	        f.seek(6,1)
	        f.write(struct.pack('>H', seismic.wave_len))# 采样点数
	        f.write(struct.pack('>h', int(1000000/seismic.sample_rate)))# 采样间隔 us
        else:
	        if seismic.is_operated==2:
	            f.seek(8,1)
	            f.write(struct.pack('>i', pick_point[i][0] ))# 手动拾取P波到时
	            f.write(struct.pack('>i', pick_point[i][1] ))# 手动拾取S波到时
	        else:
	            f.write(struct.pack('>i', pick_point[i][0] ))# 自动拾取P波到时
	            f.write(struct.pack('>i', pick_point[i][1] ))# 自动拾取S波到时
	            f.write(struct.pack('>i', 0))# 手动拾取P波到时
	            f.write(struct.pack('>i', 0))# 手动拾取S波到时
	        if point_theory_time[i][0]<65535 and point_theory_time[i][0]>0:
	            f.write(struct.pack('>i', point_theory_time[i][0] ))# 理论P波到时
	        else:
	            f.seek(4,1)
	        if point_theory_time[i][1]<65535 and point_theory_time[i][1]>0:
	            f.write(struct.pack('>i', point_theory_time[i][1] ))# 理论S波到时
	        else:
	            f.seek(4,1)

        f.write(struct.pack('>h', 2))# 增益数据类型
        f.write(struct.pack('>h', 0))# 增益
        f.seek(34,1)
        f.write(struct.pack('>h', strptime[0]))# 年
        f.write(struct.pack('>h', strptime[7]))# 日
        f.write(struct.pack('>h', strptime[3]))# 时
        f.write(struct.pack('>h', strptime[4]))# 分
        f.write(struct.pack('>h', strptime[5]))# 秒
        f.write(struct.pack('>h', 1))# 时间基准码
        f.seek(34,1)
        f.write(struct.pack('>h', 2))# 采样值单位
        f.write(struct.pack('>i', int(pow(10, 9)/seismic.sensitivity)))# 灵敏度倒数————尾数部分
        f.write(struct.pack('>h', -9))# 灵敏度倒数————指数部分
        f.write(struct.pack('>h', 7))# 物理单位
        f.write(struct.pack('>h', 1))# 设备号
        f.write(struct.pack('>h', -25))# 时间因子
        f.seek(24,1)
        
        for j in range(seismic.wave_len):
            f.write(struct.pack('>f', seismic.wave_data[i][j]))# 信号振幅

    f.close()
    
def update_sgy(path_file,sensor):
    filename=path_file+".sgy"
    f=open(filename,'wb+')
    pass
    
def gui_seismic_event_locate(seismic, manual_pickp, manual_picks, locate_algorithm):
    ## GUI调用定位算法
    ################################待考虑定位异常的返回###############################
    
    seismic.pick[:,0] = manual_pickp 
    seismic.pick[:,1] = manual_picks 
    seismic.Locate(locate_algorithm)
            
def main():
    base="."
#    base='f:/huainan_2022/update_sgy'
    i=0
    global sensor
    sensor = read_sensor(base)
    Seismic=[]
    for i in search_wavefile(base):
        Seismic.append(i)
        # print("Source Para: ", i)
    # file_name = base+'/Source.csv'
    # with open(file_name, 'w', newline='') as f:
    #     writer = csv.writer(f)
    #     writer.writerow(['File Name','Easting','Northing','Depth','Source Time','Error','MomMag','SeisMom','SourceR','Energy','Es/Ep','StatStrDp'])
    #     for i in range(len(Seismic)):
    #         writer.writerow(Seismic[i])
    
    
    ### save = DataFrame(Seismic, columns=['File Name','Northing','Easting','Depth','Source Time','Error','MomMag','SeisMom','SourceR','Energy','Es/Ep','StatStrDp'])
    ### save.to_csv(file_name)
        
if __name__ == '__main__':
    main()
    os.system("pause")