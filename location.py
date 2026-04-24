# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 08:48:22 2021

@author: Administrator
"""
################################ ransac
import numpy as np
import copy
import math
import PSO

import itertools
import ctypes


def CDLL_Simplex_PS(channel, sens_pick, sens_coord, input_vp, input_vs, norm = 2, step = 200, no_improve_thr = 10e-6):
    
    num_chan = ctypes.c_int(channel)
    #sens_pick = np.array([[1., 0.], [1., 0.], [1., 0.], [1., 0.], [1., 0.], [1., 0.], [1., 0.], [1., 0.]],dtype=np.float32)
    sens_pick=sens_pick.astype(np.float32)
    input_sens_pick = ( (ctypes.c_float * 2) * channel) (*np.ctypeslib.as_ctypes(sens_pick)) #((1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.), (1., 0.))
    # for i in range(channel):
    #     input_sens_pick[i] = np.ctypeslib.as_ctypes(sens_pick[i])
    
    # sens_coord = np.array([[0., 0., 0.], [0., 0., 1000.], [0., 1000., 0.], [0., 1000., 1000.], [1000., 0., 0.], [1000., 0., 1000.],
    #      [1000., 1000., 0.], [1000., 1000., 1000.]],dtype=np.double)
    input_sens_coord = ( (ctypes.c_double * 3) * channel) () #    ((0., 0., 0.), (0., 0., 1000.), (0., 1000., 0.), (0., 1000., 1000.), (1000., 0., 0.), (1000., 0., 1000.), (1000., 1000., 0.), (1000., 1000., 1000.))
    for i in range(channel):
        input_sens_coord[i] = np.ctypeslib.as_ctypes(sens_coord[i])
    
    vp = ctypes.c_float(input_vp)
    vs = ctypes.c_float(input_vs)
    #loc_coord = np.zeros(3,dtype=np.double)
    loc_coord = (ctypes.c_double * 3)()
    loc_time = ctypes.c_float(0.1)
    loc_resid = ctypes.c_float(0.1)
    #theo_time = np.zeros((8,2),dtype=np.float)
    theo_time = ((ctypes.c_float * 2) * channel)()
    resid_norm = ctypes.c_int(norm)  #非必要参数，缺省值为2
    start_disp = ctypes.c_float(step)  #非必要参数，缺省值为100
    max_restime = ctypes.c_float(no_improve_thr)  #非必要参数，缺省值为0.0001
    
    dll=ctypes.CDLL("Simplex_PS.dll")
    simplex=dll.Simplex_PS
    simplex.restype = ctypes.c_int
    
    # int num_chan, float pick_time[][2], double sensor_coord[][3], float p_velocity, float s_velocity, double loc_coord[3],
    #		float &loc_time, float &loc_resid, float theo_time[][2], int resid_norm = 2, float start_disp = 100, float max_restime = 0.0001);

    is_located = simplex(num_chan, input_sens_pick, input_sens_coord, vp, vs, loc_coord, ctypes.byref(loc_time), ctypes.byref(loc_resid), theo_time, resid_norm, start_disp, max_restime)
    
    # print(is_located)
    # print(loc_time.value)
    # print(loc_resid.value)
    
    np_loc_coord=np.array(loc_coord)
    theory_time=np.array(theo_time)
    return np_loc_coord, loc_time.value, loc_resid.value, theory_time

def bounded_nelder_mead(f, x_start, bounds, step=200, no_improve_thr=10e-6, no_improv_break=100, max_iter=0, alpha=0.8, gamma=1.3, rho=-0.5, sigma=0.8):
    """
    Bounded Nelder-Mead algorithm.
    bounds: list of tuples, e.g., [(x1_min, x1_max), (x2_min, x2_max), ...]
    """

    def enforce_bounds(x):
        
        # Ensure x is within bounds
        for i in range(len(x)):
            x[i] = max(bounds[i][0], min(bounds[i][1], x[i]))
        return x

    # Modify the original Nelder-Mead to enforce bounds
    dim = len(x_start)
    prev_best = f(x_start)
    no_improv = 0
    res = [[x_start, prev_best]]

    for i in range(dim):
        x = x_start.copy()
        x[i] = x[i] + step
        x = enforce_bounds(x)
        score = f(x)
        res.append([x, score])

    # Simplex iterations
    iters = 0
    while True:
        res.sort(key=lambda x: x[1])
        best = res[0][1]

        if max_iter and iters >= max_iter:
            return res[0]
        iters += 1

        if best < prev_best - no_improve_thr:
            no_improv = 0
            prev_best = best
        else:
            no_improv += 1

        if no_improv >= no_improv_break:
            return res[0]

        # Centroid
        x0 = np.mean([tup[0] for tup in res[:-1]], axis=0)

        # Reflection
        xr = enforce_bounds(x0 + alpha * (x0 - res[-1][0]))
        rscore = f(xr)
        if res[0][1] <= rscore < res[-2][1]:
            del res[-1]
            res.append([xr, rscore])
            continue

        # Expansion
        if rscore < res[0][1]:
            xe = enforce_bounds(x0 + gamma * (x0 - res[-1][0]))
            escore = f(xe)
            if escore < rscore:
                del res[-1]
                res.append([xe, escore])
                continue
            else:
                del res[-1]
                res.append([xr, rscore])
                continue

        # Contraction
        xc = enforce_bounds(x0 + rho * (x0 - res[-1][0]))
        cscore = f(xc)
        if cscore < res[-1][1]:
            del res[-1]
            res.append([xc, cscore])
            continue

        # Reduction
        x1 = res[0][0]
        nres = []
        for tup in res:
            redx = enforce_bounds(x1 + sigma * (tup[0] - x1))
            score = f(redx)
            nres.append([redx, score])
        res = nres
        
def nelder_mead(f, x_start,
                step=200, no_improve_thr=10e-6,
                no_improv_break=100, max_iter=0,
                alpha=0.8, gamma=1.3, rho=-0.5, sigma=0.8):
    '''
        @param f (function): function to optimize, must return a scalar score
            and operate over a numpy array of the same dimensions as x_start
        @param x_start (numpy array): initial position
        @param step (float): look-around radius in initial step
        @no_improv_thr,  no_improv_break (float, int): break after no_improv_break iterations with
            an improvement lower than no_improv_thr
        @max_iter (int): always break after this number of iterations.
            Set it to 0 to loop indefinitely.
        @alpha, gamma, rho, sigma (floats): parameters of the algorithm
            (see Wikipedia page for reference)
        return: tuple (best parameter array, best score)
    '''

    # init
    dim = len(x_start)
    prev_best = f(x_start)
    no_improv = 0
    res = [[x_start, prev_best]]

    for i in range(dim):
        x = copy.copy(x_start)
        x[i] = x[i] + step
        score = f(x)
        res.append([x, score])

    # simplex iter
    iters = 0
    while 1:
        # order
        res.sort(key=lambda x: x[1])
        best = res[0][1]

        # break after max_iter
        if max_iter and iters >= max_iter:
            return res[0]
        iters += 1

        # break after no_improv_break iterations with no improvement
#        print ('...best so far:', best)

        if best < prev_best - no_improve_thr:
            no_improv = 0
            prev_best = best
        else:
            no_improv += 1

        if no_improv >= no_improv_break:
            return res[0]

        # centroid
        x0 = [0.] * dim
        for tup in res[:-1]:
            for i, c in enumerate(tup[0]):
                x0[i] += c / (len(res)-1)

        # reflection
        xr = x0 + alpha*(x0 - res[-1][0])
        rscore = f(xr)
        if res[0][1] <= rscore < res[-2][1]:
            del res[-1]
            res.append([xr, rscore])
            continue

        # expansion
        if rscore < res[0][1]:
            xe = x0 + gamma*(x0 - res[-1][0])
            escore = f(xe)
            if escore < rscore:
                del res[-1]
                res.append([xe, escore])
                continue
            else:
                del res[-1]
                res.append([xr, rscore])
                continue

        # contraction
        xc = x0 + rho*(x0 - res[-1][0])
        cscore = f(xc)
        if cscore < res[-1][1]:
            del res[-1]
            res.append([xc, cscore])
            continue

        # reduction
        x1 = res[0][0]
        nres = []
        for tup in res:
            redx = x1 + sigma*(tup[0] - x1)
            score = f(redx)
            nres.append([redx, score])
        res = nres

def _row_weight(arr, index):
    if len(arr) == 0:
        return 1.0
    if np.ndim(arr) > 1 and arr.shape[1] > 4:
        return max(float(arr[index, 4]), 1e-6)
    return 1.0

def fn(start_vector):
    sum_time_resid_norm=0;
    for i in range(P_count):
        weight = _row_weight(sample_P, i)
        sum_time_resid_norm += weight * abs(math.sqrt((sample_P[i,0]-start_vector[0])**2+(sample_P[i,1]-start_vector[1])**2+(sample_P[i,2]-start_vector[2])**2) / F_vp +start_vector[3]-sample_P[i,3])**Norm;
    for i in range(S_count):
        weight = _row_weight(sample_S, i)
        sum_time_resid_norm += weight * abs(math.sqrt((sample_S[i,0]-start_vector[0])**2+(sample_S[i,1]-start_vector[1])**2+(sample_S[i,2]-start_vector[2])**2) / F_vs +start_vector[3]-sample_S[i,3])**Norm;      
    return sum_time_resid_norm

def f(start_vector):
    sum_time_resid_norm=0;
    for i in range(P_count):
        weight = _row_weight(Sens_P, i)
        sum_time_resid_norm += weight * abs(math.sqrt((Sens_P[i,0]-start_vector[0])**2+(Sens_P[i,1]-start_vector[1])**2+(Sens_P[i,2]-start_vector[2])**2) / F_vp +start_vector[3]-Sens_P[i,3])**Norm;
    for i in range(S_count):
        weight = _row_weight(Sens_S, i)
        sum_time_resid_norm += weight * abs(math.sqrt((Sens_S[i,0]-start_vector[0])**2+(Sens_S[i,1]-start_vector[1])**2+(Sens_S[i,2]-start_vector[2])**2) / F_vs +start_vector[3]-Sens_S[i,3])**Norm;      
    return sum_time_resid_norm


def ransac_microseismic_location(channel, sens_pick, sens_coord, input_vp, input_vs, max_iterations=100, epsilon=16., min_inliers=0.7, sens_weight=None):
    global P_count, S_count, sample_P, sample_S ,F_vp, F_vs, Norm
    zoom_ratio = 1000.0
    F_vp = input_vp / zoom_ratio
    F_vs = input_vs / zoom_ratio
    Norm = 2

    # 准备 P 波和 S 波数据
    Sens_P = []
    Sens_S = []
    for i in range(channel):
        if sens_pick[i, 0] > 0:
            pick_weight = sens_weight[i, 0] if sens_weight is not None else 1.0
            Sens_P.append([sens_coord[i, 0], sens_coord[i, 1], sens_coord[i, 2], sens_pick[i, 0] * zoom_ratio, max(float(pick_weight), 1e-6)])
        if sens_pick[i, 1] > 0:
            pick_weight = sens_weight[i, 1] if sens_weight is not None else 1.0
            Sens_S.append([sens_coord[i, 0], sens_coord[i, 1], sens_coord[i, 2], sens_pick[i, 1] * zoom_ratio, max(float(pick_weight), 1e-6)])
    Sens_P = np.array(Sens_P)
    Sens_S = np.array(Sens_S)

    best_model = None
    best_inliers = []
    best_residual = float('inf')

    non_zero_picks = sens_pick[sens_pick[:, 0] > 0,0]
    bounds= [[np.min(sens_coord[:, 0]) - 500, np.max(sens_coord[:, 0]) + 500], 
             [np.min(sens_coord[:, 1]) - 500, np.max(sens_coord[:, 1]) + 500], 
             [np.min(sens_coord[:, 2]) - 150, np.max(sens_coord[:, 2]) + 150], 
             [np.min(non_zero_picks) * zoom_ratio - 500, np.min(non_zero_picks) * zoom_ratio]]

    valid_range = {
        'x': (np.min(sens_coord[:, 0]) - 500, np.max(sens_coord[:, 0]) + 500),
        'y': (np.min(sens_coord[:, 1]) - 500, np.max(sens_coord[:, 1]) + 500),
        'z': (np.min(sens_coord[:, 2]) - 150, np.max(sens_coord[:, 2]) + 150),
        't': (np.min(non_zero_picks) * zoom_ratio - 500, np.min(non_zero_picks) * zoom_ratio)
    }
    if len(Sens_P) <= 9:
        # 通道数较少，计算所有组合
        all_combinations = list(itertools.combinations(range(len(Sens_P)), 4))
#        print(f"Total combinations: {len(all_combinations)}")
        for sample_indices in all_combinations:
            sample_P = Sens_P[list(sample_indices)]
            sample_S = Sens_S[list(sample_indices)] if len(Sens_S) > 0 else np.array([])
            P_count=len(sample_P)
            S_count=len(sample_S)
            # 初始猜测
            start_index=np.argmin( sample_P[:,3])
            start_vector=sample_P[start_index]
            # 使用 Nelder-Mead 优化
#            simplex = nelder_mead(fn, start_vector)
            simplex = bounded_nelder_mead(fn, start_vector, bounds)
            model_params=np.array(simplex[0])
            # 检查定位结果是否在合理范围内
            if (valid_range['x'][0] <= model_params[0] <= valid_range['x'][1] and
                valid_range['y'][0] <= model_params[1] <= valid_range['y'][1] and
                valid_range['z'][0] <= model_params[2] <= valid_range['z'][1] and
                valid_range['t'][0] <= model_params[3] <= valid_range['t'][1]):

                # 计算所有通道的残差
                
                residuals_P = np.abs((np.sqrt((Sens_P[:, 0] - model_params[0])**2 +
                                             (Sens_P[:, 1] - model_params[1])**2 +
                                             (Sens_P[:, 2] - model_params[2])**2) / F_vp +
                                     model_params[3] - Sens_P[:, 3]))
                residuals_S = np.abs((np.sqrt((Sens_S[:, 0] - model_params[0])**2 +
                                             (Sens_S[:, 1] - model_params[1])**2 +
                                             (Sens_S[:, 2] - model_params[2])**2) / F_vs +
                                     model_params[3] - Sens_S[:, 3])) if len(Sens_S) > 0 else np.array([])
    
                # 合并残差
                all_residuals = np.concatenate((residuals_P, residuals_S))
                weights_P = Sens_P[:, 4] if len(Sens_P) > 0 else np.array([])
                weights_S = Sens_S[:, 4] if len(Sens_S) > 0 else np.array([])
                all_weights = np.concatenate((weights_P, weights_S))
                weights_P = Sens_P[:, 4] if len(Sens_P) > 0 else np.array([])
                weights_S = Sens_S[:, 4] if len(Sens_S) > 0 else np.array([])
                all_weights = np.concatenate((weights_P, weights_S))
                inliers = np.where(all_residuals < epsilon)[0]
#                print('in',inliers,)
                # 更新最佳模型
                if len(inliers) / (len(Sens_P) + len(Sens_S)) >= min_inliers and np.sum(all_residuals[inliers] * all_weights[inliers]) < best_residual:
                    best_model = model_params
                    best_inliers = inliers
                    best_residual = np.sum(all_residuals[inliers] * all_weights[inliers])
    #                    print(f"New Best Model: {best_model}, Res: {best_residual}")
    else:
        # 通道数较多，采用随机采样
        # RANSAC 迭代
        for _ in range(max_iterations):
            # 随机选择最小样本集（4个 P 波或 S 波通道）
            
            sample_indices = np.random.choice(len(Sens_P), size=min(4, len(Sens_P)), replace=False)
            sample_P = Sens_P[sample_indices]
            sample_S = Sens_S[sample_indices] if len(Sens_S) > 0 else np.array([])
            P_count=len(sample_P)
            S_count=len(sample_S)
            # 初始猜测
          #  start_vector = np.mean(sample_P, axis=0)
            start_index=np.argmin( sample_P[:,3])
        #    print(input_vp)
        #    print(sample_P)
            start_vector=sample_P[start_index]
            # 使用 Nelder-Mead 优化
    #        result = minimize(f, start_vector, args=(sample_P, sample_S, F_vp, F_vs, Norm), method='Nelder-Mead')
            
 #           simplex = nelder_mead(fn, start_vector)
            simplex = bounded_nelder_mead(fn, start_vector, bounds)

            model_params=np.array(simplex[0])
            if (valid_range['x'][0] <= model_params[0] <= valid_range['x'][1] and
                valid_range['y'][0] <= model_params[1] <= valid_range['y'][1] and
                valid_range['z'][0] <= model_params[2] <= valid_range['z'][1] and
                valid_range['t'][0] <= model_params[3] <= valid_range['t'][1]):
        #        print(model_params)
                # 计算所有通道的残差
                residuals_P = np.abs((np.sqrt((Sens_P[:, 0] - model_params[0])**2 +
                                             (Sens_P[:, 1] - model_params[1])**2 +
                                             (Sens_P[:, 2] - model_params[2])**2) / F_vp +
                                     model_params[3] - Sens_P[:, 3]))
                residuals_S = np.abs((np.sqrt((Sens_S[:, 0] - model_params[0])**2 +
                                             (Sens_S[:, 1] - model_params[1])**2 +
                                             (Sens_S[:, 2] - model_params[2])**2) / F_vs +
                                     model_params[3] - Sens_S[:, 3])) if len(Sens_S) > 0 else np.array([])
        
        
                # 合并残差
                all_residuals = np.concatenate((residuals_P, residuals_S))
        ##        print(all_residuals)
        #        print(all_residuals,epsilon)
                inliers = np.where(all_residuals < epsilon)[0]
        
                # 更新最佳模型
                if len(inliers) / (len(Sens_P) + len(Sens_S)) >= min_inliers and np.sum(all_residuals[inliers] * all_weights[inliers]) < best_residual:
                    best_model = model_params
                    best_inliers = inliers
                    best_residual = np.sum(all_residuals[inliers] * all_weights[inliers])
    #                print(f"New Best Model: {best_model} Res: {best_residual}")
            
    # 使用内点重新计算模型
    if best_model is not None:
        sample_P = Sens_P[best_inliers[best_inliers < len(Sens_P)]]
        sample_S = Sens_S[best_inliers[best_inliers >= len(Sens_P)] - len(Sens_P)] if len(Sens_S) > 0 else np.array([])
        P_count=len(sample_P)
        S_count=len(sample_S)


  #      simplex = nelder_mead(fn, best_model)
        while(1):
            simplex = bounded_nelder_mead(fn, start_vector, bounds)
            model_params=np.array(simplex[0])
            if (valid_range['x'][0] <= model_params[0] <= valid_range['x'][1] and
                valid_range['y'][0] <= model_params[1] <= valid_range['y'][1] and
                valid_range['z'][0] <= model_params[2] <= valid_range['z'][1] and
                valid_range['t'][0] <= model_params[3] <= valid_range['t'][1]):
                
                break
            else:
                residuals_P = np.abs((np.sqrt((Sens_P[:, 0] - model_params[0])**2 +
                                             (Sens_P[:, 1] - model_params[1])**2 +
                                             (Sens_P[:, 2] - model_params[2])**2) / F_vp +
                                     model_params[3] - Sens_P[:, 3]))
                residuals_S = np.abs((np.sqrt((Sens_S[:, 0] - model_params[0])**2 +
                                             (Sens_S[:, 1] - model_params[1])**2 +
                                             (Sens_S[:, 2] - model_params[2])**2) / F_vs +
                                     model_params[3] - Sens_S[:, 3])) if len(Sens_S) > 0 else np.array([])
                all_residuals = np.concatenate((residuals_P, residuals_S))
        ##        print(all_residuals)
        #        print(all_residuals,epsilon)
#                print('cut',model_params)
                while(1):
                    epsilon*= 1.2
                    inliers = np.where(all_residuals < epsilon)[0]
                    if len(inliers)>P_count+S_count:
                        break
#                print('success')
                sample_P = Sens_P[inliers[inliers < len(Sens_P)]]
                sample_S = Sens_S[inliers[inliers >= len(Sens_P)] - len(Sens_P)] if len(Sens_S) > 0 else np.array([])
                P_count=len(sample_P)
                S_count=len(sample_S)

        simplex[0][3]=simplex[0][3] / zoom_ratio
        loc_coord=np.array(simplex[0])
        sum_time_resid_norm = simplex[1]
        
        final_model = loc_coord

        # 计算残差
        
        total_weight = np.sum(sample_P[:, 4]) + np.sum(sample_S[:, 4]) if (P_count + S_count) > 0 else 1.0
        time_resid=pow((sum_time_resid_norm / max(total_weight, 1e-6)), 1.0/Norm) / zoom_ratio
        loc_resid=time_resid * input_vp
        # 计算理论到时
        theory_time = np.zeros((channel, 2))
        for i in range(channel):
            radius = math.sqrt((sens_coord[i, 0] - final_model[0])**2 +
                              (sens_coord[i, 1] - final_model[1])**2 +
                              (sens_coord[i, 2] - final_model[2])**2)
            theory_time[i, 0] = final_model[3] + radius / input_vp
            theory_time[i, 1] = final_model[3] + radius / input_vs
#        print('new')
        return final_model[:3], final_model[3], loc_resid, theory_time
    else:
#        print("old")
        return location(channel, sens_pick, sens_coord, input_vp, input_vs, sens_weight=sens_weight)



def location(channel, sens_pick, sens_coord, input_vp, input_vs, sens_weight=None):
    global P_count, S_count, Sens_P, Sens_S ,F_vp, F_vs, Norm
    Norm=2
    zoom_ratio = 1000.0
    F_vp=input_vp / zoom_ratio
    F_vs=input_vs / zoom_ratio
    Sens_P=[]
    Sens_S=[]
    # print(sens_pick)
    # print(sens_coord)
    for i in range(channel):
        if sens_pick[i,0]>0:
            pick_weight = sens_weight[i, 0] if sens_weight is not None else 1.0
            Sens_P.append([sens_coord[i,0], sens_coord[i,1], sens_coord[i,2], sens_pick[i,0]*zoom_ratio, max(float(pick_weight), 1e-6)])
        if sens_pick[i,1]>0:
            pick_weight = sens_weight[i, 1] if sens_weight is not None else 1.0
            Sens_S.append([sens_coord[i,0], sens_coord[i,1], sens_coord[i,2], sens_pick[i,1]*zoom_ratio, max(float(pick_weight), 1e-6)])    

    P_count=len(Sens_P)
    S_count=len(Sens_S)
    All_pick = np.sum(np.array(Sens_P)[:, 4]) + np.sum(np.array(Sens_S)[:, 4]) if (P_count + S_count) > 0 else 1.0
    Sens_P =np.array(Sens_P)
    Sens_S =np.array(Sens_S)
    
    ################ 粒子群定位
    # down_boundary=[np.min(sens_coord[:,0])-500, np.min(sens_coord[:,1])-500, np.min(sens_coord[:,2])-150, np.min(sens_pick[:,0])-500]
    # up_boundary=[np.max(sens_coord[:,0])+500, np.max(sens_coord[:,1])+500, np.max(sens_coord[:,2])+150, np.max(sens_pick[:,0])+500]
    # down_boundary = np.array(down_boundary)
    # up_boundary = np.array(up_boundary)

    # down_boundary=[np.min(sens_coord[:,0])-1000, np.min(sens_coord[:,1])-1000, np.min(sens_coord[:,2])-1000, np.min(sens_pick[:,0])-1000]
    # up_boundary=[np.max(sens_coord[:,0])+1000, np.max(sens_coord[:,1])+1000, np.max(sens_coord[:,2])+1000, np.max(sens_pick[:,0])+1000]
    # pso=PSO.PSO(func=f, dim=4,  lb=down_boundary, ub=up_boundary )#,c1=0.1, c2=0.1,w=0.1
    # pso.run()
    # loc_coord=np.array(pso.gbest_x)
    # loc_coord[3]=loc_coord[3] / zoom_ratio
    # sum_time_resid_norm = pso.gbest_y
    non_zero_picks = sens_pick[sens_pick[:, 0] > 0,0]
    bounds=np.array(  [[np.min(sens_coord[:, 0]) - 500, np.max(sens_coord[:, 0]) + 500], 
             [np.min(sens_coord[:, 1]) - 500, np.max(sens_coord[:, 1]) + 500], 
             [np.min(sens_coord[:, 2]) - 150, np.max(sens_coord[:, 2]) + 150], 
             [np.min(non_zero_picks) * zoom_ratio - 500, np.min(non_zero_picks) * zoom_ratio]])
    
    ################# simplex定位
    start_index=np.argmin( Sens_P[:,3])
#    print(input_vp)
    # print('start',Sens_P[start_index])

    start_vector=Sens_P[start_index]
    while(1):
#        simplex = nelder_mead(f, start_vector)
        simplex = bounded_nelder_mead(f, start_vector, bounds)

    
        simplex[0][3]=simplex[0][3] / zoom_ratio
        loc_coord=np.array(simplex[0])
        sum_time_resid_norm = simplex[1]
        
    

        within_bounds = np.all((loc_coord >= bounds[:, 0]) & (loc_coord <= bounds[:, 1]))
        if within_bounds==True:
     #       print('inzone')
            break
        if Sens_P.shape[0] < 4:
#            print("Sens_P",Sens_P)
            break
        max_value_index = np.argmax(Sens_P[:, 3])
        
        # 使用布尔索引移除该行
        # 创建一个布尔掩码，所有行初始都为 True
        mask = np.ones(Sens_P.shape[0], dtype=bool)
        # 将需要移除的行设置为 False
        mask[max_value_index] = False
        
        # 应用掩码创建新的数组 subSens_P
        Sens_P = Sens_P[mask]
        P_count=len(Sens_P)



    
    time_resid=pow((sum_time_resid_norm / All_pick), 1.0/Norm) / zoom_ratio
    loc_resid=time_resid * input_vp###################################需按P、S波残差分别计算
    
    theory_time = np.zeros((channel,2))

    for i in range(channel):
        Radius=math.sqrt((sens_coord[i,0]-loc_coord[0])**2+(sens_coord[i,1]-loc_coord[1])**2+(sens_coord[i,2]-loc_coord[2])**2);#传感器距离
        theory_time[i][0] = (loc_coord[3] + Radius/input_vp)
        theory_time[i][1] = (loc_coord[3] + Radius/input_vs)
#    print('Location:',loc_coord[:],' Residual:', loc_resid)
    return loc_coord[0:3], loc_coord[3], loc_resid, theory_time

def Rotation_RelativeLoc(loc):
    relative_loc=np.zeros(3)
    relative_loc[0]=600+(loc[1]-484054.181)*math.sin(-0.7867416)-(loc[0]-3326819.692)*math.cos(-0.7867416)#################
    relative_loc[1]=(loc[1]-484054.181)*math.cos(-0.7867416)+(loc[0]-3326819.692)*math.sin(-0.7867416)####################
    relative_loc[2]=loc[2]-3332.09-0.11*(relative_loc[0]-600)
    return relative_loc

def main():
    
    # sens_pick=np.array([ [ 0.099, 0 ],[ 0.1, 0 ],[ 0.1, 0 ],[ 0.1, 0 ],[ 0.1, 0 ],[ 0.1, 0 ],[ 0.1, 0 ],[ 0.1, 0 ] ])
    # sens_coord=np.array([ [ 0.,0.,0. ],[ 0.,0.,1000. ],[ 0.,1000.,0. ],[ 0.,1000.,1000. ],[ 1000.,0.,0. ],[ 1000.,0.,1000. ],[ 1000.,1000.,0. ],[ 1000.,1000.,1000. ] ])
    # vp=4400
    # vs=2800
    # channel=8

    channel=16
    sens_pick=np.array([[0.        , 0.        ] ,[0.        , 0.        ] ,[0.        , 0.        ] ,[0.54478125, 0.        ] ,[0.        , 0.        ],
 [0.        , 0.        ] ,[0.479125  , 0.        ] ,[0.4795625 , 0.        ] ,[0.        , 0.        ] ,[0.        , 0.        ] ,[0.        , 0.        ],
 [0.        , 0.        ] ,[0.        , 0.        ] ,[0.        , 0.        ] ,[0.483125  , 0.        ] ,[0.4744375 , 0.        ]] )
    sens_coord=np.array([[87552.82 ,31695.31  ,-458.98] ,[87501.17 ,31752.35  ,-442.61] ,[87456.59 ,31801.31  ,-440.89], [87395.1  ,31869.84  ,-441.64],
 [87341.11 ,31929.03  ,-436.85] ,[87285.45 ,31986.23  ,-441.38] ,[87215.63 ,32025.73  ,-444.8 ] ,[87145.96 ,32063.85  ,-444.05] ,[87681.17 ,31754.61  ,-459.98],
 [87627.35 ,31813.52  ,-461.98] ,[87566.2  ,31881.55  ,-462.91] ,[87513.54 ,31939.16  ,-459.8 ] ,[87455.79 ,32002.56  ,-464.17] ,[87398.86 ,32065.64  ,-470.  ],
 [87330.96 ,32115.58  ,-468.98] ,[87256.7  ,32156.78  ,-461.98]] )
    vp=4000
    vs=2310
    
    loc, loc_time, loc_resid, theory_time = ransac_microseismic_location ( channel, sens_pick, sens_coord, vp, vs)
#    loc, loc_time, loc_resid, theory_time = location ( channel, sens_pick, sens_coord, vp, vs)
#    loc, loc_time, loc_resid, theory_time = pso_location ( channel, sens_pick, sens_coord, vp, vs)

#    loc, loc_time, loc_resid, theory_time = CDLL_Simplex_PS ( channel, sens_pick, sens_coord, vp, vs)


    print('result:',loc, loc_time, loc_resid, theory_time)    
    
if __name__ == '__main__':
    main()
    
