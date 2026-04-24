# -*- coding: utf-8 -*-
"""
Created on Fri Dec  6 14:44:30 2024

@author: roger
"""
import numpy as np
import csv
# import win32com.client
import os
from datetime import datetime

class projconf():
    def __init__(self,path="."):
        self.path=path
        print(f"[DEBUG] 配置文件根目录: {self.path}")  # 添加此行
        self.file_index = -1
        self.obj_files = []
        self.mtl_files = []

        self.sensor,self.vp, self.vs=self.read_sensor()

        # self.seisdata=self.read_mdb()
        self.filedates = self.find_data_dates(path)

        self.find_obj()


    def find_data_dates(self, base_path):
        data_dates = set()
    
        for year_dir in os.listdir(base_path):
            try:
                year = int(year_dir)
                year_path = os.path.join(base_path, year_dir)
    
                if not os.path.isdir(year_path):
                    continue
    
                for month_dir in os.listdir(year_path):
                    try:
                        month = int(month_dir)
                        month_path = os.path.join(year_path, month_dir)
    
                        if not os.path.isdir(month_path):
                            continue
    
                        for day_dir in os.listdir(month_path):
                            try:
                                day = int(day_dir)
                                day_path = os.path.join(month_path, day_dir)
    
                                if not os.path.isdir(day_path):
                                    continue
    
                                # Check if there are any .sgy files in the day directory
                                if any(f.endswith('.sgy') for f in os.listdir(day_path)):
                                    date = datetime(year, month, day)
                                    data_dates.add(date)
                            except ValueError:
                                pass
                    except ValueError:
                        pass
            except ValueError:
                pass
    
        return sorted(data_dates)
    

    # def read_sensor(self):
    #     ## 导入传感器、波速、灵敏度、采样率等信息，仅应用于TXT、fos波形文件
    #     file_path = os.path.join(self.path, "sensor.csv")
    #     csv_data = []
    #     with open(file_path, newline='') as f:
    #         reader = csv.reader(f)
    #         next(reader)  # 跳过表头
    #         for line in reader:
    #             row = [float(x) if x.replace('.','',1).isdigit() else 0 for x in line]
    #             csv_data.append(row)
    #     sensor = np.array(csv_data)
    #     sensor[:, [2, 1]] = sensor[:, [1, 2]]
    #     sensors = sensor[:, 1:4]
    #     return sensors - [0, 0, 3325]

    def find_obj(self):

        self.obj_files = []
        self.mtl_files = []

        # 递归扫描所有子目录（包括 14321 目录）
        for root, dirs, files in os.walk(self.path):
            for file in files:
                file_path = os.path.join(root, file)
                if file.endswith(".obj"):
                    self.obj_files.append(file_path)
                elif file.endswith(".mtl"):
                    self.mtl_files.append(file_path)

        # 按文件名排序（可选）
        self.obj_files.sort()
        self.mtl_files.sort()
        # 加载隧道模型（如果有的话）
        with os.scandir(self.path) as entries:
            for entry in entries:
                if entry.is_file():
                    if entry.name.endswith('.obj'):
                        self.obj_files.append(entry.path)
                    elif entry.name.endswith('.mtl'):
                        self.mtl_files.append(entry.path)                        
#                        mtl_files[entry.name] = entry.path


    def read_sensor(self):
        file_path = os.path.join(self.path, "sensor.csv")
        print("sensor",file_path)
        # 检查文件是否存在
        if not os.path.exists(file_path):
            print(f"文件 {file_path} 不存在，返回空数组。")
            return np.array([]),0,0  # 返回空的 NumPy 数组
        
        csv_data = []
        try:
            with open(file_path, newline='') as f:
                reader = csv.reader(f)
                next(reader)  # 跳过表头
                for line in reader:
                    row = [float(x) if x.replace('.', '', 1).lstrip('-').isdigit() else 0 for x in line]
                    csv_data.append(row)
            
            sensor = np.array(csv_data)
            sensor[:, [2, 1]] = sensor[:, [1, 2]]  # 列交换
            sensors = sensor[:, 1:4]
            vp = sensor[0, 5]
            vs = sensor[0, 6]
            return sensors,vp,vs  # 假设这是您的业务逻辑要求的偏移 - [0, 0, 3325] 
        except Exception as e:
            print(f"读取文件 {file_path} 时发生错误: {e}")
            return np.array([]),0,0  # 发生错误时也返回空数组

    def read_seiscsv(self):
        file_path = os.path.join(self.path, "seis.csv")
        # 检查文件是否存在
        if not os.path.exists(file_path):
            print(f"文件 {file_path} 不存在，返回空数组。")
            return []
            
        csv_data = []
        with open(file_path, 'r') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)  # 跳过表头
            for row in reader:
                line=[0.,0.,0.,0.,0.,0.,0.]
                line[0] = float(row[0])
                line[1] = float(row[1])
                line[2] = float(row[2])
                line[3] = float(row[3])
                line[4] = row[4]
                line[6] = float(row[6])
                csv_data.append(line)
            # msevents = np.array(csv_data)
            return csv_data
            


#     def read_mdb(self):
#         file_path = os.path.join(self.path, 'Seismic.mdb')
# #        full_path = 'Seismic.mdb'
#         conn = win32com.client.Dispatch('ADODB.Connection')
#         conn_str = (
#             r'PROVIDER = Microsoft.ACE.OLEDB.12.0;'
#             r'DATA SOURCE=' + file_path
#         )
#
#         try:
#             conn.Open(conn_str)
#         except Exception as e:
#             print(f"连接数据库时发生错误: {e}")
#             return []
#
#         rs = win32com.client.Dispatch(r'ADODB.Recordset')
#         sql_query = """
#         select Easting, Northing, Depth, Energy, Error, MomentMagnitude, [Serial Time]
#         from Source
#         order by DateTime asc
#         """
#
#         try:
#             rs.Open(sql_query, conn, 1, 3)
# #            columns = [rs.Fields(i).Name for i in range(rs.Fields.Count)]
#             result_array = []
#             while not rs.EOF:
#                 row = [rs.Fields(i).Value for i in range(rs.Fields.Count)]
#                 result_array.append(row)
#                 rs.MoveNext()
#             return result_array
#         except Exception as e:
#             print(f"查询过程中发生错误: {e}")
#             return []
#         finally:
#             if rs.State == 1:
#                 rs.Close()
#             if conn.State == 1:
#                 conn.Close()


