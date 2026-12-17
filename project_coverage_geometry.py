# -*- coding: utf-8 -*-
"""复用项目pixel_to_pt的连续几何关系和translate_z的标定参数。
不修改原项目文件。去掉取整/限位只用于几何反算，并输出往返残差。
"""
import importlib
import inspect
import math


def delta_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


class ProjectGeometry:
    def __init__(self, fov_source="calibrated", function_name="re_absoute_coordinate_test_invert",
                 reverse_pan=None, reverse_tilt=None, pan_offset=0.0, tilt_offset=0.0):
        module = importlib.import_module("utils.pixel_to_pt")
        self.function = getattr(module, function_name)
        params = inspect.signature(self.function).parameters
        self.X = float(params['X'].default)
        self.Y = float(params['Y'].default)
        self.reverse_pan = params['reverse_pan'].default if reverse_pan is None else bool(reverse_pan)
        self.reverse_tilt = params['reverse_tilt'].default if reverse_tilt is None else bool(reverse_tilt)
        self.pan_sign = 1 if self.reverse_pan else -1
        self.tilt_sign = 1 if self.reverse_tilt else -1
        self.pan_offset = float(pan_offset)
        self.tilt_offset = float(tilt_offset)
        self.fov_source = fov_source
        self.zoom_module = None
        if fov_source == "calibrated":
            self.zoom_module = importlib.import_module("utils.translate_z")
            # 当前项目换算是22*x+1。由函数本身求斜率，避免另写成23。
            self.sdk_zero = float(self.zoom_module.onviftosdk_z(0.0))
            self.sdk_scale = float(self.zoom_module.onviftosdk_z(1.0))-self.sdk_zero
            value2 = float(self.zoom_module.onviftosdk_z(2.0))
            if self.sdk_scale <= 0 or abs(value2-self.sdk_zero-2*self.sdk_scale)>1e-8:
                raise ValueError('当前脚本要求onviftosdk_z为正斜率线性换算')
        elif fov_source != "logged":
            raise ValueError('ZOOM_FOV_SOURCE必须是calibrated或logged')

    @staticmethod
    def tilt(value):
        value = float(value)
        return value-360.0 if value>180.0 else value

    def forward_continuous(self, wide, u, v, width, height):
        p0, t0, _ = wide['ptz'];t0=self.tilt(t0)
        f=self.X/(2*math.tan(math.radians(wide['viewing_angle_dict']['x'])/2))
        x=(u/width-.5)*self.X/f
        y=(v/height-.5)*self.Y/f
        a=math.asin(max(-1,min(1,(y*math.cos(math.radians(t0))+math.sin(math.radians(t0)))/math.sqrt(1+x*x+y*y))))
        b=math.asin(max(-1,min(1,x/(math.sqrt(1+x*x+y*y)*math.cos(a)))))
        return [float(p0)+self.pan_sign*math.degrees(b)+self.pan_offset,
                t0+self.tilt_sign*(math.degrees(a)-t0)+self.tilt_offset]

    def inverse_center(self, wide, view, width, height):
        p0,t0,_=map(float,wide['ptz']);t0=self.tilt(t0)
        p,t,_=map(float,view['ptz']);t=self.tilt(t)
        b=math.radians(delta_deg(p-self.pan_offset,p0)/self.pan_sign)
        a=math.radians(t0+(t-self.tilt_offset-t0)/self.tilt_sign)
        # 原函数asin取主值；拒绝超出可唯一反求分支的姿态，不伪造像素。
        if abs(a)>=math.pi/2 or abs(b)>=math.pi/2:
            raise ValueError('视点超出原像素转PT公式可唯一反算的主值分支')
        right=math.sin(b)*math.cos(a)
        vertical=math.sin(a)
        depth=math.cos(b)*math.cos(a)
        ref=math.radians(t0)
        local_y=vertical*math.cos(ref)-depth*math.sin(ref)
        local_z=vertical*math.sin(ref)+depth*math.cos(ref)
        if local_z<=1e-10:
            raise ValueError('该抓拍中心不在初始广角前方，不能应用平面窗口模型')
        f=self.X/(2*math.tan(math.radians(wide['viewing_angle_dict']['x'])/2))
        u=width*(.5+f*right/local_z/self.X)
        v=height*(.5+f*local_y/local_z/self.Y)
        p_check,t_check=self.forward_continuous(wide,u,v,width,height)
        residual=max(abs(delta_deg(p_check,p)),abs(t_check-t))
        if residual>1e-6:
            raise ValueError('像素/PT反算往返检查不通过：%.9f度'%residual)
        return u,v,residual

    def zoom_fov(self, view):
        if self.fov_source=='logged':
            return tuple(float(view['viewing_angle_dict'][a]) for a in ['x','y'])
        z=(float(view['ptz'][2])-self.sdk_zero)/self.sdk_scale
        config=self.zoom_module.CAMERA_CONFIG
        values=[]
        for axis in ['horizontal','vertical']:
            c=config[axis]
            denominator=float(c['k3'])+z
            if abs(denominator)<1e-12:
                raise ValueError('变焦标定模型分母为零')
            angle=float(c['k1'])*math.exp(float(c['k2'])/denominator)
            if not math.isfinite(angle) or not 0<angle<180:
                raise ValueError('标定模型计算的FoV无效：%s'%angle)
            values.append(angle)
        return tuple(values)

    def rectangle(self, wide, view, width, height):
        u,v,residual=self.inverse_center(wide,view,width,height)
        fx,fy=self.zoom_fov(view)
        wx=float(wide['viewing_angle_dict']['x']);wy=float(wide['viewing_angle_dict']['y'])
        w=width*math.tan(math.radians(fx)/2)/math.tan(math.radians(wx)/2)
        h=height*math.tan(math.radians(fy)/2)/math.tan(math.radians(wy)/2)
        return dict(center_u_px=u,center_v_px=v,window_width_px=w,window_height_px=h,
                    left=u-w/2,right=u+w/2,top=v-h/2,bottom=v+h/2,
                    mapped_fov_x_deg=fx,mapped_fov_y_deg=fy,
                    inverse_roundtrip_error_deg=residual,fov_source=self.fov_source)

    def info(self):
        return dict(pixel_module='utils.pixel_to_pt',pixel_function=self.function.__name__,
                    sensor_X=self.X,sensor_Y=self.Y,reverse_pan=self.reverse_pan,
                    reverse_tilt=self.reverse_tilt,pan_offset=self.pan_offset,
                    tilt_offset=self.tilt_offset,zoom_fov_source=self.fov_source,
                    zoom_module='utils.translate_z' if self.zoom_module else None,
                    approximation='continuous inverse pixel/PT center + planar axis-aligned zoom window',
                    control_rounding_and_clamping='excluded only for geometric inversion')
