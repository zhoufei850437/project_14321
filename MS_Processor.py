# -*- coding: utf-8 -*-
"""
Created on Wed Jan 29 17:47:37 2025

@author: roger
"""

import logging
import multiprocessing
import os
import time
from functools import partial
from tqdm import tqdm

import numpy as np
import h5py
import tensorflow as tf

from data_reader import DataReader_pred
from model import ModelConfig, UNet
from postprocess import (
    extract_amplitude,
    extract_picks,
    save_picks,
    save_picks_json,
    save_prob_h5,
)
from visulization import plot_waveform

tf.compat.v1.disable_eager_execution()
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

import csv
import location
import source
import struct
import STALTA
from scipy import integrate, signal
import pandas as pd

def predict_phasenet(model_dir, data_dir, result_dir="results", result_fname="picks", batch_size=20, highpass_filter=0.0, min_p_prob=0.3, min_s_prob=0.3, mpd=50, amplitude=False, plot_figure=False, save_prob=False):
    """
    Predict seismic phase picks using PhaseNet model.

    Args:
        model_dir (str): Path to the model checkpoint directory.
        data_array (np.ndarray): Input data array with shape (num_samples, num_channels, num_timesteps).
        result_dir (str): Directory to save the results.
        result_fname (str): Base name for the result files.
        batch_size (int): Batch size for prediction.
        highpass_filter (float): Highpass filter frequency.
        min_p_prob (float): Probability threshold for P pick.
        min_s_prob (float): Probability threshold for S pick.
        mpd (float): Minimum peak distance.
        amplitude (bool): Whether to extract amplitude values.
        plot_figure (bool): Whether to plot waveforms.
        save_prob (bool): Whether to save probability values.
    """
    current_time = time.strftime("%y%m%d-%H%M%S")
    log_dir = os.path.join(result_dir, "pred", current_time)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if plot_figure:
        figure_dir = os.path.join(log_dir, 'figures')
        if not os.path.exists(figure_dir):
            os.makedirs(figure_dir)

    if save_prob:
        prob_dir = os.path.join(log_dir, 'probs')
        if not os.path.exists(prob_dir):
            os.makedirs(prob_dir)
        h5 = h5py.File(os.path.join(result_dir, "result.h5"), "w", libver='latest')
        prob_h5 = h5.create_group("/prob")

    logging.info("Pred log: %s" % log_dir)

    # Initialize DataReader_pred with the input NumPy array

    data_reader = DataReader_pred(
        format="numpy",
        data_dir=data_dir,
        amplitude=amplitude,
        highpass_filter=highpass_filter,
    )

    logging.info("Dataset size: {}".format(data_reader.num_data))

    with tf.compat.v1.name_scope('Input_Batch'):
        dataset = data_reader.dataset(batch_size)
        batch = tf.compat.v1.data.make_one_shot_iterator(dataset).get_next()

    config = ModelConfig(X_shape=data_reader.X_shape)
    with open(os.path.join(log_dir, 'config.log'), 'w') as fp:
        fp.write('\n'.join("%s: %s" % item for item in vars(config).items()))

    model = UNet(config=config, input_batch=batch, mode="pred")
    sess_config = tf.compat.v1.ConfigProto()
    sess_config.gpu_options.allow_growth = True

    with tf.compat.v1.Session(config=sess_config) as sess:
        saver = tf.compat.v1.train.Saver(tf.compat.v1.global_variables(), max_to_keep=5)
        init = tf.compat.v1.global_variables_initializer()
        sess.run(init)

        latest_check_point = tf.train.latest_checkpoint(model_dir)
        logging.info(f"Restoring model from {latest_check_point}")
        saver.restore(sess, latest_check_point)

        picks = []
        amps = [] if amplitude else None
        if plot_figure:
            multiprocessing.set_start_method('spawn')
            pool = multiprocessing.Pool(multiprocessing.cpu_count())

        for _ in tqdm(range(0, data_reader.num_data, batch_size)):
            if amplitude:
                pred_batch, X_batch, amp_batch, fname_batch, t0_batch, station_batch = sess.run(
                    [model.preds, batch[0], batch[1], batch[2], batch[3], batch[4]],
                    feed_dict={model.drop_rate: 0, model.is_training: False},
                )
            else:
                pred_batch, X_batch, fname_batch, t0_batch, station_batch = sess.run(
                    [model.preds, batch[0], batch[1], batch[2], batch[3]],
                    feed_dict={model.drop_rate: 0, model.is_training: False},
                )
            from argparse import Namespace
            config = Namespace(min_p_prob=min_p_prob, min_s_prob=min_s_prob, mpd=mpd)
            picks_ = extract_picks(preds=pred_batch, fnames=fname_batch, station_ids=station_batch, t0=t0_batch, config=config)
            picks.extend(picks_)
            if amplitude:
                amps_ = extract_amplitude(amp_batch, picks_)
                amps.extend(amps_)

            if plot_figure:
                pool.starmap(
                    partial(
                        plot_waveform,
                        figure_dir=figure_dir,
                    ),
                    zip(X_batch, pred_batch, [x.decode() for x in fname_batch]),
                )

            if save_prob:
                save_prob_h5(pred_batch, [x.decode() for x in fname_batch], prob_h5)

        save_picks(picks, result_dir, amps=amps, fname=result_fname+".csv")
        save_picks_json(picks, result_dir, dt=data_reader.dt, amps=amps, fname=result_fname+".json")

    print(
        f"Done with {sum([len(x) for pick in picks for x in pick.p_idx])} P-picks and {sum([len(x) for pick in picks for x in pick.s_idx])} S-picks"
    )
    return 0
    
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

def read_sgy2(path,file):
    seismic=seismic_event()

    # file_fullname = os.path.split(path_file)[1]
    # filename = os.path.splitext(file_fullname)[0]##############################################获取微震时间，待完善
    
    # strptime = time.strptime(filename, '%Y%m%d%H%M%S')
    # timestr = time.strftime('%m-%d-%Y %H:%M:%S', strptime)  
    # seismic.event_time=timestr






    if file not in file_cache or not file_cache[file]:
        raise FileNotFoundError(f"文件 {file} 未在缓存中找到")
    
    # 如果有多个路径，这里取第一个（可根据需求修改）
    filepath = file_cache[file][0]  


    f=open(filepath,'rb')

    f.seek(3212)
    seismic.channel = struct.unpack('>h', f.read(2))[0]# 通道数

    f.seek(2,1)
    sample_interval = struct.unpack('>h', f.read(2))[0]# 采样间隔 us
#    seismic.sample_rate = 1000000/sample_interval
    seismic.sample_rate = 32000################################################################
#    seismic.sample_rate = struct.unpack('>h', f.read(2))[0]# 采样率 ################################################################
    f.seek(2,1)
    seismic.wave_len = struct.unpack('>H', f.read(2))[0]# 采样点数
    f.seek(2,1)
    isIBM=struct.unpack('>H', f.read(2))[0]

    f.seek(3356)
#    seismic.wave_len = struct.unpack('>i', f.read(4))[0]# 采样点数
#    f.seek(3354)
    
    # f.seek(2,1)
    # f.write(struct.unpack('>h', 5))# 采样数据格式
    # f.seek(3254)
    # f.write(struct.unpack('>h', 1))# 测量系统单位
    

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
        if zoom_z>=0:
            seismic.sens_coord[i,2] = sens_coord_z*float(zoom_z)
        else:
            seismic.sens_coord[i,2] = -sens_coord_z/float(zoom_z)
        if zoom_xy>=0:
            seismic.sens_coord[i,0] = sens_coord_x*float(zoom_xy)
            seismic.sens_coord[i,1] = sens_coord_y*float(zoom_xy)            
        else:
            seismic.sens_coord[i,0] = -sens_coord_x/float(zoom_xy)            
            seismic.sens_coord[i,1] = -sens_coord_y/float(zoom_xy)  
            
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
        
        all_bytes.extend(f.read(4 * seismic.wave_len)) # 每个 IBM 浮点数占 4 字节
        # 将字节数据转换为 uint32 数组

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
#    print(seismic.sens_coord)
    
    f.close()
#    print(seismic.sens_coord)
#    print(seismic.loc_coord)
    
    
    readtime=str(tmptime0)+'-'+str(tmptime1)+' '+str(tmptime2)+':'+str(tmptime3)+':'+str(tmptime4)
#    print(readtime)
    # strptime = time.strptime(readtime, '%Y-%j %H:%M:%S')
    # timestr = time.strftime('%m-%d-%Y %H:%M:%S', strptime)  
    # seismic.event_time=timestr
    seismic.sensitivity=1 #########################################################################
    seismic.qp=150 ################################################################
    seismic.qs=120 ################################################################

    return seismic.wave_data


# 读取picks.csv文件
samplerate=32000
downrate=3200


event_len= 2000./samplerate*downrate
Event_interval= 2000./samplerate*downrate
end_of_event= 31000./samplerate*downrate


def parse_pick_cell(cell, cast=float):
    """Parse a picks.csv cell into a flat list of values."""
    if cell is None:
        return []
    cell = cell.strip()
    if not cell or cell == "[]":
        return []

    cleaned = cell.replace("[", "").replace("]", "")
    values = []
    for item in cleaned.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(cast(item))
        except ValueError:
            continue
    return values


def compute_channel_mean_confidence(p_probs, s_probs):
    all_probs = [float(x) for x in p_probs + s_probs if x is not None]
    if not all_probs:
        return 0.0
    return float(np.mean(all_probs))


def confidence_gain(mu, alpha_base=2.0):
    mu = float(np.clip(mu, 0.0, 1.0))
    return alpha_base * (1.0 + mu / 2.0)


def piecewise_confidence_mapping(prob, theta=0.6, gamma_low=2.0, gamma_high=2.0):
    prob = float(np.clip(prob, 0.0, 1.0))
    theta = float(np.clip(theta, 1e-6, 1.0 - 1e-6))

    if prob <= theta:
        return theta * ((prob / theta) ** gamma_low)
    return 1.0 - (1.0 - theta) * (((1.0 - prob) / (1.0 - theta)) ** gamma_high)


def noise_penalty(mu, beta=0.3, mu_floor=0.05):
    mu = float(np.clip(mu, 0.0, 1.0))
    return beta * max(mu_floor, 1.0 - mu)


def compute_event_channel_weights(
    channel_num,
    event_probs,
    channel_mean_conf,
    alpha_base=2.0,
    theta=0.6,
    gamma_low=2.0,
    gamma_high=2.0,
    beta=0.3,
    mu_floor=0.05,
    epsilon=1e-4,
):
    raw_weights = []
    for channel_idx, prob in zip(channel_num, event_probs):
        mu = channel_mean_conf[channel_idx]
        raw = (
            confidence_gain(mu, alpha_base=alpha_base)
            * piecewise_confidence_mapping(prob, theta=theta, gamma_low=gamma_low, gamma_high=gamma_high)
            * (1.0 - noise_penalty(mu, beta=beta, mu_floor=mu_floor))
        )
        raw_weights.append(max(raw, epsilon))

    weights = np.asarray(raw_weights, dtype=np.float64)
    if weights.size and np.mean(weights) > 0:
        weights /= np.mean(weights)
    return weights

def is_fos_noise(channel_num, wave, threshold=0.8, min_high_corr_pairs=3):
    """
    判断给定通道之间是否存在高度相关（或反相关）的噪声信号
    
    参数:
    channel_num: list[int] - 通道编号数组，如 [0, 2, 4, 5]
    wave: ndarray - 形状为 (m, n) 的数组，m 是通道数，n 是采样点数
    threshold: float - 相关系数阈值（默认 0.9）
    min_high_corr_pairs: int - 最少需要多少对高相关（默认 3）
    
    返回:
    bool - 如果高相关对数 ≥ min_high_corr_pairs，返回 True，否则 False
    """
    if len(channel_num) < 2:
        return False
    
    channels_data = wave[channel_num, :]
    num_channels = len(channel_num)
    
    high_corr_count = 0  # 统计高相关对数
    
    for i in range(num_channels):
        for j in range(i + 1, num_channels):
            corr = np.corrcoef(channels_data[i], channels_data[j])[0, 1]
            
            if np.abs(corr) > threshold:
                high_corr_count += 1
                
                # 如果已经满足条件，可以提前返回
                if high_corr_count >= min_high_corr_pairs:
                    return True
    
    return high_corr_count >= min_high_corr_pairs

def find_avg_pwave(arr):
    # arr 是一个 32×30 的数组，其中 arr[i][j] 是第 i 个通道的第 j 个到时

    results = []

    # 遍历数组中的每一个到时
    for i in range(32):
        for j in range(30):
#            for k in range(16):
#                for l in range(30):
                if arr[i][j]>0:
                    close_times = []  # 用于存放和当前到时差距小于500的到时

                    # 再次遍历数组，寻找和当前到时差距小于500的到时
                    for m in range(32):
                        for n in range(30):
                            if arr[m][n]>0 and abs(arr[m][n] - arr[i][j]) < event_len and i!=m:
                                close_times.append(arr[m][n])
                        if len(close_times) >= 4:  # 如果找到4个，则记录这几个通道到时的平均数
                            results.append(sum(close_times) / len(close_times))
#                            print('close_times=', close_times)
                            
                            break
                    if len(close_times) >= 4:
                        break

    # 返回所有找到的平均值
    if len(results)==0:
        return [0]
    elif len(results)==1:
        if results[0]>end_of_event:
            return [0]
        else:
            return [results[0]]
    else:
        rtvalue=[]
        results.sort() 
        if results[0]>end_of_event:
            return [0]
        else:
            
            rtvalue.append(results[0])
            for i in range(len(results)-1):
                if results[i+1]-results[i]>Event_interval and results[i+1]<end_of_event:
                    rtvalue.append(results[i+1])
            return rtvalue
def find_event(arr, conf_arr, phase_arr, trig):
	close_times=[]
	trig_index=[]
	trig_prob=[]
	trig_phase=[]
	for m in range(32):
           for n in range(30):
                if arr[m][n]>0 and abs(arr[m][n] - trig) < event_len:
                       close_times.append(arr[m][n])
                       trig_index.append(m)
                       trig_prob.append(conf_arr[m][n])
                       trig_phase.append(int(phase_arr[m][n]))
                       break
#	is_same=sorted(close_times) ####################################
#	if is_same[2]-is_same[1]<5:
#		return [0],[0]
	return close_times, trig_index, trig_prob, trig_phase
	
def wave_filt(wav):
    lowband=50# 2*截止频率/采样频率
    highband=500
    b, a = signal.butter(4, [lowband,highband], 'bandpass',fs=32000/2)
    wav = signal.filtfilt(b, a, wav)
    


    return wav


def write_output(sens_coord,data_dir):
    with open('results/picks.csv', 'r') as csvfile:#results/results/picks.csv
        reader = csv.reader(csvfile, delimiter='\t')
        next(reader)
        # 遍历每一行
        num=0
        pick=np.zeros((32,30))
        pick_prob=np.zeros((32,30), dtype=np.float64)
        pick_phase=np.zeros((32,30), dtype=np.int32)
        channel_mean_conf=np.zeros(32, dtype=np.float64)
    
        results=[]
        results.append(['path_file', 'x', 'y', 'z', 'loc_time', 'mom_mag', 'seis_mom', 'source_rad', 'energy_relea', 'es_ep'])
        for row in reader:
            # 提取第1列和第3列数据
            column1 = row[0]
            channel_idx = num % 32
            p_idx = parse_pick_cell(row[2], cast=int) if len(row) > 2 else []
            p_prob = parse_pick_cell(row[3], cast=float) if len(row) > 3 else []
            s_idx = parse_pick_cell(row[4], cast=int) if len(row) > 4 else []
            s_prob = parse_pick_cell(row[5], cast=float) if len(row) > 5 else []

            channel_mean_conf[channel_idx] = compute_channel_mean_confidence(p_prob, s_prob)
            if p_idx:
                selected_idx = p_idx[:30]
                selected_prob = p_prob[:len(selected_idx)]
                selected_phase = [0] * len(selected_idx)
            else:
                selected_idx = s_idx[:30]
                selected_prob = s_prob[:len(selected_idx)]
                selected_phase = [1] * len(selected_idx)

            if len(selected_prob) < len(selected_idx):
                selected_prob = selected_prob + [0.0] * (len(selected_idx) - len(selected_prob))

            if selected_idx:
                pick[channel_idx,:len(selected_idx)] = selected_idx
                pick_prob[channel_idx,:len(selected_prob)] = selected_prob
                pick_phase[channel_idx,:len(selected_phase)] = selected_phase
            """

            
            # 将字符串转换为整数列表，过滤掉空字符串
            if column3[0]==0:# s波拾取变p波拾取
            # 输出结果
            
    
            
            
            if num%32==31:   # 通道数
    #            filename=column1[9:27]
    #            print("第1列数据：", column1,num)
                
            """
            if num%32==31:
                trig=find_avg_pwave(pick)
                if trig[0]:
                    wave_data = read_sgy2(data_dir,column1)
                    for trig_time in trig:
                        pick_times, channel_num, event_probs, event_phase = find_event(pick, pick_prob, pick_phase, trig_time)
                        if not pick_times:
                            continue

                        if is_fos_noise(channel_num, wave_data) ==True:
                            print('fonoise',column1)
                            continue

                        event_weights = compute_event_channel_weights(channel_num, event_probs, channel_mean_conf)
                        locationpick=np.zeros((32, 2))
                        locationweight=np.zeros((32, 2), dtype=np.float64)
                        for k, channel_id in enumerate(channel_num):
                            # 当前定位主链沿用候选事件里被选中的到时，但不再等权处理各通道。
                            locationpick[channel_id,0] = pick_times[k]
                            locationpick[channel_id,0] = pick_times[k]
                            locationweight[channel_id,0] = event_weights[k]

                        print(column1)
                        locationpick=locationpick/downrate

                        loc, loc_time, loc_resid, theory_time = location.ransac_microseismic_location(
                            32,
                            locationpick,
                            sens_coord,
                            3200,
                            1800,
                            sens_weight=locationweight,
                        )

                        source_out = source.source_para(wave_data, locationpick, sens_coord, loc, theory_time, 32000, 3200, 1800, sensitivity=1, p_atten=200, s_atten=150)
                        mom_mag=source_out[0]
                        seis_mom=source_out[1]
                        source_rad=source_out[2]
                        energy_relea=source_out[3]
                        es_ep=source_out[4]
                        stat_strdp=source_out[5]
                        results.append([column1[:], loc[0], loc[1], loc[2], loc_time, mom_mag, seis_mom, source_rad, energy_relea, es_ep])
                    """
    #                print("第1列数据：", column1)
    #                print("trig：", trig)
                    for i in range(len(trig)):
                        # find_avg_pwave从各通道提取若干微震事件，下面的find_event等对单个事件进行单独处理
                         pick_times, channel_num=find_event(pick,trig[i])
                         if pick_times[0]:
    #                         print("channel_num=",channel_num)

                             wave_data = read_sgy2(data_dir,column1)
                             
                             if is_fos_noise(channel_num, wave_data) ==True:
                                 print('fonoise',column1)
                                 continue
                             # isSeis, sta_pick = STALTA.trig_mult_channel(filt_data[channel_num, :], samplerate)#CDLL_Threshold_and_STALTA
                             # if isSeis==False:
                             #     print('sta_pick\n',sta_pick[:,0])
                             
                             
    
                             locationpick=np.zeros((32, 2))
                             for k in range(len(channel_num)):
                                locationpick[channel_num[k],0] = pick_times[k]
                        #     print("loc pick\n",locationpick[channel_num])
                             print(column1)
                             locationpick=locationpick/downrate
                             
                    #         loc, loc_time, loc_resid, theory_time = location.location ( 32, locationpick, sens_coord, 3200, 1800)
                             loc, loc_time, loc_resid, theory_time = location.ransac_microseismic_location ( 32, locationpick, sens_coord, 3200, 1800)

                    #         print(loc)
                            # print(loc,'\t',loc_resid)
    
                             source_out = source.source_para(wave_data, locationpick, sens_coord, loc, theory_time, 32000, 3200, 1800, sensitivity=1, p_atten=200, s_atten=150)
    #  source_para() return [avg_MomMag, avg_SeisMom, avg_r0, avg_Energy, avg_EsEp, avg_StatStrDp]
                             mom_mag=source_out[0]
                             seis_mom=source_out[1]
                             source_rad=source_out[2]
                             energy_relea=source_out[3]
                             es_ep=source_out[4]
                             stat_strdp=source_out[5]
             #                eventtime=
                             results.append([column1[:], loc[0], loc[1], loc[2], loc_time, mom_mag, seis_mom, source_rad, energy_relea, es_ep])
                             
    #                         source(column1)
                
                
                    """
                pick=np.zeros((32,30))
                pick_prob=np.zeros((32,30), dtype=np.float64)
                pick_phase=np.zeros((32,30), dtype=np.int32)
                channel_mean_conf=np.zeros(32, dtype=np.float64)
            
            num=num+1
    ###################################################################################################
    # 保存初步筛选结果
        with open('output.csv', 'w', newline='') as file: 
            writer = csv.writer(file)
            writer.writerows(results)
    ###################################################################################################
    # 匹配至博的定位结果
def norm2zhibo(sens_coord):
    output_df = pd.read_csv('output.csv')
    
    # 确保列索引是整数型
    output_df.columns = range(output_df.shape[1])
    
    # 定义各列的范围
    
    range_1 = (np.min(sens_coord[:,0])-500, np.max(sens_coord[:,0])+500)  # 第1列的范围
    range_2 = (np.min(sens_coord[:,1])-500, np.max(sens_coord[:,1])+500)  # 第2列的范围
    range_3 = (np.min(sens_coord[:,2])-100, np.max(sens_coord[:,2])+100)  # 第3列的范围
    range_5 = (-8., 2.)  # 第5列的范围
    range_6 = (0, 1000000.)  # 第6列的范围
    
    # 初始化一个列表用于存储需要保留的行索引
    rows_to_keep = []
    
    # 遍历output.csv的每一行，检查第1、2、3、5、6列的值是否在给定范围内
    for index, row in output_df.iterrows():
        value_1 = row[1]
        value_2 = row[2]
        value_3 = row[3]
        value_5 = row[5]
        value_6 = row[8]
    #    print(value_1)
        
        # 检查是否所有值都在范围内
        if (range_1[0] <= value_1 <= range_1[1] and
            range_2[0] <= value_2 <= range_2[1] and
            range_3[0] <= value_3 <= range_3[1] and
            range_5[0] <= value_5 <= range_5[1] and
            range_6[0] <= value_6 <= range_6[1]):
            
            # 如果都在范围内，则保留该行
            rows_to_keep.append(index)
    
    # 使用记录的行索引来过滤DataFrame，只保留符合条件的行
    filtered_output_df = output_df.loc[rows_to_keep]
    
    # 提取需要的列并重命名
    seis_df = filtered_output_df.iloc[:, [1, 2, 3, 8, 0, 6, 5]]
    seis_df.columns = ['X', 'Y', 'Z', 'Energy', 'filename', 'SeisMom', 'MomMag']
    seis_df['Energy'] = seis_df['Energy'] *1.###############################################################仅方便出报告用
    # 保存提取的列到seis.csv
    seis_df.to_csv('seis.csv', index=False)



if __name__ == "__main__":  
    data_dir="/Volumes/ESD-USB/sgy/01_14"
    
    predict_phasenet(
        model_dir="model/190703-214543",
        data_dir=data_dir,
        result_dir="results",
        result_fname="picks",
        batch_size=20,
        highpass_filter=0.0,
        min_p_prob=0.3,
        min_s_prob=0.3,
        mpd=50,
        amplitude=False,
        plot_figure=False,
        save_prob=False,
    ) # sgy/
    print("到时拾取完成！")
    sens_coord=np.array([[54757.8,34308.4,-598.2],
    [54709.6,34340.6,-603.2],
    [54676.2,34362.7,-600.1],
    [54643.4,34384.9,-595.4],
    [54585.6,34424,-589.5],
    [54527.8,34463.2,-585.1],
    [54469.2,34502.4,-576.4],
    [54411.7,34541.6,-570.4],
    [54353,34580.9,-564.2],
    [54295,34620.1,-555.1],
    [54236.9,34659.2,-551.7],
    [54178.8,34698.1,-552.5],
    [54120.8,34737.3,-547.8],
    [54062.8,34776.5,-544.3],
    [53988.2,34827,-536.5],
    [53988.2,34827,-536.5],
    [54837.2,34500.1,-616.4],
    [54803.7,34522.4,-609.2],
    [54771.2,34544.7,-601.6],
    [54738.1,34566.8,-596.5],
    [54680.4,34605.7,-587.9],
    [54621.6,34645.2,-585.4],
    [54565.2,34683.7,-594.5],
    [54507.4,34722.6,-603.7],
    [54449.2,34761.9,-605.8],
    [54391.4,34800.6,-602.8],
    [54333.5,34839.8,-600.3],
    [54276.4,34877.8,-593.7],
    [54217.9,34917.8,-585.1],
    [54160.2,34956.3,-581.3],
    [54102.6,34994.7,-577.1],
    [54102.6,34994.7,-577.1]
    ] )
    
    
    file_cache = {}  # {filename: [full_path1, full_path2]}
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f not in file_cache:
                file_cache[f] = []
            file_cache[f].append(os.path.join(root, f))
            
    
    write_output(sens_coord,data_dir)
    norm2zhibo(sens_coord)
    
