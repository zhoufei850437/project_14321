import sys
import numpy as np
import csv
import time
import pyvista as pv
from pyvistaqt import QtInteractor
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QToolBar, QAction, QPushButton, QLabel, QButtonGroup
from PyQt5.QtCore import QTimer,pyqtSignal ,QObject
# import win32com.client  # 假设您正在 Windows 环境下运行此代码
import conf
import os
import math
from PyQt5.QtWidgets import QApplication
class SignalHandler(QObject):
    # 定义一个信号，当小球被点击时发出
    sphere_clicked = pyqtSignal(int)

class SeismicVis(QLabel):
    def __init__(self, parent=None,path="."):
        super().__init__(parent)

        self.path = path
        self.conf = conf.projconf(self.path)  # 关键修复
        self.locmode = False
        self.evnmode = False
        self.loc_actor = None
        self.old_actor = None
        self.seis_actor = None
        self.mapper = None
        self.selected_sphere_index = None  # 记录当前选中的小球索引
        self.blocks = pv.MultiBlock()
        self.signal_handler = SignalHandler()
        self.result = []
        
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.button_group = QButtonGroup()
        # 创建三个可切换按钮，并添加到 QButtonGroup 中
        buttonr1 = QPushButton("三维可视化")
        buttonr2 = QPushButton("        侧剖面")
        buttonr1.setObjectName("views")
        buttonr2.setObjectName("views2")
        buttonr1.clicked.connect(lambda: self.initUI(path=self.path))
        buttonr2.clicked.connect(lambda: self.initUI(path=self.path))
        buttonr1.setCheckable(True)  # 启用可切换属性
        buttonr2.setCheckable(True)  # 启用可切换属性
        self.button_group.addButton(buttonr1, id=0)  # 添加按钮并指定 ID
        self.button_group.addButton(buttonr2, id=1)  # 添加按钮并指定 ID
        buttonr1.setChecked(True)
        # 设置按钮组为互斥模式
        self.button_group.setExclusive(True)
        hright_top_layout = QHBoxLayout()        
        hright_top_layout.addWidget(buttonr1)
        hright_top_layout.addWidget(buttonr2)
        hright_top_layout.setSpacing(0)
        hright_top_layout.addStretch(1)
        # zright_top_layout = QVBoxLayout(left_frame)
        # right_top_label = QLabel("波形展示", left_frame)
        # right_top_label.setStyleSheet("color: #FFFFFF;font-weight: bold;line-height: 20px;letter-spacing: 0px;text-align: left;")
        # zright_top_layout.addWidget(left_label)

        # control_row_layout = QHBoxLayout()
        # zright_top_layout.addLayout(control_row_layout)
        layout.addLayout(hright_top_layout)
        
        
        
        # 创建 PyVista 的交互器
        self.plotter = QtInteractor(self)
        self.plotter.set_background('#FFFFFF')#111213
        control_row_layout = QHBoxLayout()

        button1 = QPushButton("俯视图")
        button2 = QPushButton("剖面1")
        button3 = QPushButton("剖面2")
        button4 = QPushButton("所有事件")
        button5 = QPushButton("云图")
        button6 = QPushButton("正交视口")
     #   button1.clicked.connect(lambda: self.plotter.view_vector((0, 0, 1), (0, 1, 0)))
     #   button2.clicked.connect(lambda: self.plotter.view_vector((0, 1, 0), (0, 0, 1)))
     #   button3.clicked.connect(lambda: self.plotter.view_vector((-1, 0, 0), (0, 0, 1)))# lambda: 
        button1.clicked.connect(lambda: self.plotter.view_vector((0, 0, 1), (math.sin(math.radians(214)), math.cos(math.radians(214)),  0)))
        button2.clicked.connect(lambda: self.plotter.view_vector((-math.sin(math.radians(214)), -math.cos(math.radians(214)), 0), (0, 0, 1)))
        button3.clicked.connect(lambda: self.plotter.view_vector((math.cos(math.radians(214)), -math.sin(math.radians(214)), 0), (0, 0, 1)))# lambda: 
        button4.clicked.connect(lambda: self.plotter.reset_camera())
        button5.clicked.connect(lambda: self.plotter.reset_camera())
        button6.clicked.connect(lambda: self.plotter.reset_camera())
        control_row_layout.addWidget(button1)
        control_row_layout.addWidget(button2)
        control_row_layout.addWidget(button3)
        control_row_layout.addWidget(button4)
        control_row_layout.addWidget(button5)
        control_row_layout.addWidget(button6)
        control_row_layout.setSpacing(0)
        control_row_layout.addStretch(1)
        layout.addLayout(control_row_layout)
        layout.addWidget(self.plotter.interactor)
#        self.plotter.show_axes_all()
        self.plotter.add_axes(
            color='w',xlabel='E',ylabel='N',zlabel='D', z_color='#70FFFC',


            shaft_length=0.7,
            tip_length=0.3,
            ambient=0.5,
            label_size=(0.4, 0.16),
            viewport=(0, 0, 0.15, 0.15)
         #   x_color='#FF8C64',y_color='#009340',
        )
        self.plotter.view_xy()
        


        # 定时器用于定期检查数据库更新
        # self.camera_toolbar = SimpleCameraToolbar(self.plotter, self)
        # self.layout().addWidget(self.camera_toolbar)


    def initUI(self, path=".",date=[0,0]):
        self.plotter.clear()# clear_actors clear
        self.plotter.enable_lightkit()

#        print(path)
        self.path = path
        self.read_obj()
        self.load_data()
        # 初始化传感器数据
        self.sensor_plot()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_data)
        self.timer.start(10000)  # 每10秒检查一次数据库更新
        self.plotter.reset_camera()
        


    def read_obj(self):

        # 对于每个 .obj 文件，尝试找到与之匹配的 .mtl 文件并导入
        
        second_button = self.button_group.button(1)
        
        # 检查第二个按钮是否被按下
        if second_button.isChecked():
            self.plotter.import_obj(self.conf.obj_files[1], self.conf.mtl_files[1])
        else:            self.plotter.import_obj(self.conf.obj_files[0], self.conf.mtl_files[0])
        xa, ya, za = 53612.727,35084.2709,-580.0000
        xb, yb, zb = 53719.8318,35250.0170,-580.0000
        da=672.4    
 
 
        db=685.3  

 

        x1 = math.sin(56./180*math.pi)*da+xa
        y1 = ya-math.cos(56./180*math.pi)*da
        z1 = za
        
        x2 = math.sin(56./180*math.pi)*db+xb
        y2 = yb-math.cos(56./180*math.pi)*db
        z2 = zb
        
        # 创建线段
        line = pv.Line((x1, y1, z1), (x2, y2, z2))
        
        # 将线段转换为管状几何体，设置半径控制粗细
        tube = line.tube(radius=5)
        
        # 创建一个绘图对象
        # 添加管状几何体到绘图对象
        self.plotter.add_mesh(tube, color='red')
#         for obj_file in obj_files:
#             obj_filename = os.path.basename(obj_file)
#             mtl_filename = os.path.splitext(obj_filename)[0] + ".mtl"
    
#             # 如果存在对应的 .mtl 文件，则使用它
# #            print(obj_file,mtl_files[mtl_filename])
#             self.plotter.import_obj(obj_file, mtl_files[mtl_filename])

        
    def caldensity(self, centers, mesh):

        points = mesh.points  
        centers = centers  
        distances_squared = np.sum((points[:, np.newaxis, :] - centers[np.newaxis, :, :])**2, axis=2)  
          
        # 检查哪些距离小于100  
        close_enough = distances_squared < 100000  
          
        # 计算每个点有多少个中心点在其附近（即有多少个 True 在对应的行中）  
        physical_params = np.sum(close_enough, axis=1)  
    
        mesh.point_data['Microseismic Density'] = physical_params
        
    def covariance(point_coorx, point_coory, point_coorz):
        # 定义声速和噪声方差
        vp = 4000
        sigv = 400
        sigt = 0.001
        
        # 传感器坐标数组
        sensor_coor = np.array([[114.119,187.343,-458.984],
    [191.07,187.292,-442.623],
    [257.281,187.443,-440.889],
    [349.364,186.955,-441.654],
    [429.469,187.192,-436.862],
    [509.23,190.028,-441.377],
    [585.386,215.218,-444.811],
    [660.433,241.213,-444.06],
    [71.847,52.414,-459.984],
    [151.639,52.72,-461.978],
    [243.107,52.336,-462.914],
    [321.149,52.655,-459.814],
    [406.905,52.85,-464.168],
    [491.878,52.654,-470.004],
    [574.489,69.413,-468.993],
    [654.895,96.761,-461.987]])
    
        n = len(sensor_coor)
        matrixA = np.zeros((n, 4))
        matrixW = np.zeros((n, n))
    
        for i in range(n):
            dx = point_coorx - sensor_coor[i, 0]
            dy = point_coory - sensor_coor[i, 1]
            dz = point_coorz - sensor_coor[i, 2]
            dist_squared = dx**2 + dy**2 + dz**2
    
            # 检查距离平方是否为正数
            if dist_squared < 0:
                raise ValueError("Distance squared cannot be negative.")
            
            dist = np.sqrt(dist_squared)
            tmp = 1 / (vp * dist)
            
            matrixA[i, 0] = 1
            matrixA[i, 1] = dx * tmp
            matrixA[i, 2] = dy * tmp
            matrixA[i, 3] = dz * tmp
            
            pt_pv = -dist / (vp * vp)
            matrixW[i, i] = 1 / (sigv**2 * pt_pv**2 + sigt**2)
    
        # 计算协方差矩阵
        mAT = matrixA.T
        mO = np.dot(np.dot(mAT, matrixW), matrixA)
        
        try:
            # 计算逆矩阵
            mO_inv = np.linalg.inv(mO)
            
            # 计算子矩阵的行列式
            sub_det = mO_inv[1, 1] * mO_inv[2, 2] - mO_inv[1, 2] * mO_inv[2, 1]
            
            return pow(sub_det, 0.25)
        except np.linalg.LinAlgError:
            # 如果矩阵奇异，则返回一个特定的值或抛出异常
            return np.inf  # 或者根据需求返回其他值        
            
    def load_data(self):
        # 初始加载数据
        self.result = self.conf.read_seiscsv()#read_mdb
#        print(self.result)
        self.seis_plot(self.result)

    def update_data(self):
        new_result = self.conf.read_seiscsv()#read_mdb
        if new_result != self.result:
            self.seis_plot(new_result, self.result)
            self.result = new_result
        
    def sensor_plot(self):
        sensormodel = pv.MultiBlock()
#        print(self.conf.sensor)
        for i in range(len(self.conf.sensor)):
            cylin = pv.Cylinder(center=self.conf.sensor[i], direction=(0.0, 0.0, 1.0), radius=10, height=20)
            sensormodel.append(cylin)
        merged_spheres = sensormodel.combine()
        self.plotter.add_mesh(merged_spheres, color="w", pbr=True, metallic=0.5, roughness=0.5)

    def single_seism(self, seism):
        # if self.loc_actor==None:
        # if self.old_actor:

        if self.seis_actor is not None:
            self.seis_actor.visibility = False
        
        if self.loc_actor is None or self.old_actor is None:
            red_sphere = pv.Sphere(center=[0.,0.,0.], radius=30, theta_resolution=20, phi_resolution=20)
            self.loc_actor = self.plotter.add_mesh(red_sphere, color='r', name='loc_ms')
            self.loc_actor.SetPosition(seism)
    
            # 初始化灰色小球并隐藏
            gray_sphere = pv.Sphere(center=[0.,0.,0.], radius=28, theta_resolution=20, phi_resolution=20)
            self.old_actor = self.plotter.add_mesh(gray_sphere, color=[0.7, 0.7, 0.7], name='old_ms')
            self.old_actor.SetPosition(seism)
            self.old_actor.visibility = False
        else:
            # 更新灰色小球位置为上次红色小球的位置，并显示它
            last_position = self.loc_actor.GetCenter()
            print("last_position",last_position,"seism",seism)
            self.old_actor.SetPosition(last_position) 
            self.old_actor.visibility = True
            # 更新红色小球位置为新的地震坐标
            self.loc_actor.SetPosition(seism)

        self.plotter.reset_camera()
        
    def seis_plot(self, result, old_result=None):
        if self.loc_actor and self.old_actor:
            self.old_actor.visibility = False
            self.seis_plot.visibility = False
            
        seism = np.zeros((len(result), 3))
        serial_times = [row[6] for row in result]

        for i in range(len(result)):
            seism[i][0] = result[i][0]
            seism[i][1] = result[i][1]
            seism[i][2] = result[i][2] 
        
        if old_result is not None:
            old_seism = np.zeros((len(old_result), 3))
            old_serial_times = [row[6] for row in old_result]
            for i in range(len(old_result)):
                old_seism[i][0] = old_result[i][0]
                old_seism[i][1] = old_result[i][1]
                old_seism[i][2] = old_result[i][2] 

            added = [i for i in range(len(serial_times)) if serial_times[i] not in old_serial_times]
            removed = [j for j in range(len(old_serial_times)) if old_serial_times[j] not in serial_times]
            common_serial_times = set(serial_times) & set(old_serial_times)
            changed = [i for i in range(len(serial_times)) if serial_times[i] in common_serial_times and not np.all(seism[i] == old_seism[old_serial_times.index(serial_times[i])])]


            for j in removed:
                sphere_name = f'sphere_{old_serial_times[j]}'
                if sphere_name in self.blocks:
                    del self.blocks[sphere_name]

            # 更新改变位置或属性的小球
            for i in changed:
                sphere_name = f'sphere_{serial_times[i]}'
                del self.blocks[sphere_name]
                
                sphere = pv.Sphere(center=seism[i], radius=pow(result[i][3],1./3), theta_resolution=20, phi_resolution=20)
                sphere['Moment Magnitude'] = np.repeat(result[i][6], sphere.n_points)
                self.blocks[f'sphere_{serial_times[i]}'] = sphere

            # 添加新增的小球
            for i in added:
                sphere = pv.Sphere(center=seism[i], radius=pow(result[i][3],1./3), theta_resolution=20, phi_resolution=20)
                sphere['Moment Magnitude'] = np.repeat(result[i][6], sphere.n_points)
                self.blocks[f'sphere_{serial_times[i]}'] = sphere


        else:
            for i in range(len(result)):
                sphere = pv.Sphere(center=seism[i], radius=pow(result[i][3],1./3), theta_resolution=20, phi_resolution=20)
                sphere['Moment Magnitude'] = np.repeat(result[i][6], sphere.n_points)
                self.blocks[f'sphere_{serial_times[i]}'] = sphere
                

        if hasattr(self, 'seis_actor'):
            self.plotter.remove_actor(self.seis_actor)
            
        self.seis_actor, self.mapper = self.plotter.add_composite(self.blocks, cmap='rainbow', show_scalar_bar=True,
                     scalar_bar_args={ 'position_y': 0.03})# scalar_bar_args={'color': 'w', 'position_y': 0.03})
        self.plotter.enable_block_picking(callback=self.callback, side="left")
        self.plotter.reset_camera()
        
    def callback(self,index, *args):
        if self.selected_sphere_index == index:
            # 如果再次点击同一个小球，则取消选中
            self.mapper.block_attr[index].color = None
#            print(f"Deselected sphere with ID: {index}")
            self.selected_sphere_index = None
        else:
            # 如果有之前选中的小球，先将其颜色恢复为默认
            if self.selected_sphere_index is not None:
                self.mapper.block_attr[self.selected_sphere_index].color = None
            
            # 将新点击的小球变为红色，并记录其索引
            self.mapper.block_attr[index].color = "w"
            print(f"Selected sphere with ID: {index}")
            self.selected_sphere_index = index
#            self.sphere_clicked.emit(index-1)
            self.signal_handler.sphere_clicked.emit(index-1)

    def closeEvent(self, event):
        self.plotter.close()
        event.accept()  # 确保关闭事件继续传播
        

    

# class SimpleCameraToolbar(QWidget):
#     def __init__(self, plotter, parent=None):
#         super().__init__(parent)
#         self.plotter = plotter
#         self.initUI()

#     def initUI(self):
#         layout = QHBoxLayout(self)

#         # Create toolbar with buttons for different views
#         toolbar = QToolBar("Camera Position", self)

#         view_actions = {
#             "Top (-Z)": lambda: self.plotter.view_vector((0, 0, 1), (0, 1, 0)),
#             "Bottom (+Z)": lambda: self.plotter.view_vector((0, 0, -1), (0, 1, 0)),
#             "Front (-Y)": lambda: self.plotter.view_vector((0, 1, 0), (0, 0, 1)),
#             "Back (+Y)": lambda: self.plotter.view_vector((0, -1, 0), (0, 0, 1)),
#             "Left (-X)": lambda: self.plotter.view_vector((1, 0, 0), (0, 0, 1)),
#             "Right (+X)": lambda: self.plotter.view_vector((-1, 0, 0), (0, 0, 1)),
#             "Isometric": lambda: self.plotter.view_vector((1, 1, 1), (0, 0, 1)),
#             "Reset": lambda: self.plotter.reset_camera(),
#         }

#         for label, method in view_actions.items():
#             action = QAction(label, self)
#             action.triggered.connect(method)
#             toolbar.addAction(action)

#         layout.addWidget(toolbar)
#         self.setLayout(layout)

if __name__ == "__main__":

    app = QApplication(sys.argv)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 假设 14321 目录与脚本同级
    data_path = os.path.join(script_dir, "14321")
    widget = SeismicVis(path=data_path)
    widget.initUI()
    widget.show()
    sys.exit(app.exec_())