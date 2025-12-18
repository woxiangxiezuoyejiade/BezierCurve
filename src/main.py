import math
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import moderngl
import moderngl_window as mglw
from PIL import Image
import inspect

# 计算贝塞尔曲线点
def de_casteljau(points: List[Tuple[float, float]], t: float) -> Tuple[float, float]:
    temp = [list(p) for p in points]
    n = len(temp)
    for k in range(1, n):
        for i in range(n - k):
            temp[i][0] = (1.0 - t) * temp[i][0] + t * temp[i + 1][0]
            temp[i][1] = (1.0 - t) * temp[i][1] + t * temp[i + 1][1]
    return temp[0][0], temp[0][1]


# B样条基函数（德布尔算法）
def b_spline_basis(i: int, k: int, t: float, knots: List[float]) -> float:
    # 0次B样条基函数
    if k == 0:
        return 1.0 if knots[i] <= t < knots[i + 1] else 0.0

    # 递归计算B样条基函数
    denom1 = knots[i + k] - knots[i]
    denom2 = knots[i + k + 1] - knots[i + 1]

    term1 = 0.0
    if denom1 > 1e-10:  # 避免除零
        term1 = ((t - knots[i]) / denom1) * b_spline_basis(i, k - 1, t, knots)

    term2 = 0.0
    if denom2 > 1e-10:  # 避免除零
        term2 = ((knots[i + k + 1] - t) / denom2) * b_spline_basis(i + 1, k - 1, t, knots)

    return term1 + term2


# 计算B样条曲线上的点
def b_spline_point(points: List[Tuple[float, float]], t: float, degree: int = 3) -> Tuple[float, float]:
    n = len(points)
    # 控制点数量必须大于等于次数+1
    if n < degree + 1:
        # 如果控制点不够，降级为较低次数
        effective_degree = max(0, n - 2)
        degree = effective_degree

    # 生成均匀节点向量
    knots = [0.0] * (degree + 1) + [i / (n - degree) for i in range(1, n - degree)] + [1.0] * (degree + 1)

    # 计算点
    x, y = 0.0, 0.0
    for i in range(n):
        basis = b_spline_basis(i, degree, t, knots)
        x += basis * points[i][0]
        y += basis * points[i][1]

    return x, y


# 均匀采样曲线
def sample_curve(points: List[Tuple[float, float]], segments: int = 1000, curve_type: str = "bezier",
                 degree: int = 3) -> List[Tuple[float, float]]:
    if len(points) < 2:
        return []

    if curve_type.lower() == "bezier":
        return [de_casteljau(points, i / segments) for i in range(segments + 1)]
    elif curve_type.lower() == "b-spline":
        return [b_spline_point(points, i / segments, degree) for i in range(segments + 1)]
    else:
        return []


# 屏幕坐标转为NDC坐标
def screen_to_ndc(xpos: float, ypos: float, width: int, height: int) -> Tuple[float, float]:
    x = 2.0 * xpos / float(width) - 1.0
    y = 1.0 - 2.0 * ypos / float(height)
    return x, y


class CurveApp(mglw.WindowConfig):
    title = "Bezier/B-Spline Curve (moderngl)"
    gl_version = (3, 3)
    resizable = True
    samples = 4

    resource_dir = Path(__file__).parent.resolve()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # 保险起见：显式把本类的鼠标事件方法绑定到窗口回调
        # 这样无论 WindowConfig 内部有没有自动绑定，都能收到鼠标事件
        if hasattr(self.wnd, "mouse_press_event_func"):
            self.wnd.mouse_press_event_func = self.mouse_press_event
        if hasattr(self.wnd, "mouse_release_event_func"):
            self.wnd.mouse_release_event_func = self.mouse_release_event
        if hasattr(self.wnd, "mouse_position_event_func"):
            self.wnd.mouse_position_event_func = self.mouse_position_event
        if hasattr(self.wnd, "mouse_drag_event_func"):
            self.wnd.mouse_drag_event_func = self.mouse_drag_event
        if hasattr(self.wnd, "mouse_scroll_event_func"):
            self.wnd.mouse_scroll_event_func = self.mouse_scroll_event

        self.control_points: List[Tuple[float, float]] = []
        self.history: List[List[Tuple[float, float]]] = [[]]
        self.is_dragging: bool = False
        self.selected_index: int = -1
        self.hover_index: int = -1

        # 新增：曲线类型选择
        self.curve_type = "bezier"  # 默认使用贝塞尔曲线
        self.b_spline_degree = 3  # B样条曲线次数

        # 着色器程序
        self.basic_prog = self.load_program(
            vertex_shader='shaders/basic.vert',
            fragment_shader='shaders/basic.frag'
        )
        self.gradient_prog = self.load_program(
            vertex_shader='shaders/basic.vert',
            fragment_shader='shaders/gradient.frag'
        )
        self.dot_prog = self.load_program(
            vertex_shader='shaders/basic.vert',
            fragment_shader='shaders/dot.frag'
        )

        # 全屏四边形（用于背景）
        quad = np.array([
            #   x,    y,   u,   v
            -1.0, -1.0, 0.0, 1.0,  # 左下角
            1.0, -1.0, 1.0, 1.0,  # 右下角
            1.0, 1.0, 1.0, 0.0,  # 右上角
            -1.0, 1.0, 0.0, 0.0,  # 左上角
        ], dtype='f4')
        idx = np.array([0, 1, 2, 2, 3, 0], dtype='i4')
        self.quad_vbo = self.ctx.buffer(quad.tobytes())
        self.quad_ibo = self.ctx.buffer(idx.tobytes())
        self.quad_vao = self.ctx.vertex_array(
            self.basic_prog,
            [(self.quad_vbo, '2f 2f', 'aPos', 'aTex')],
            self.quad_ibo
        )

        # 共享动态缓冲区  多个顶点数组对象vao关联同一个顶点缓冲对象vbo
        self.dynamic_vbo = self.ctx.buffer(reserve=4 * 4 * 4096)  # 最多约256个顶点 (2f 2f)
        self.dynamic_vao_basic = self.ctx.vertex_array(
            self.basic_prog,
            [(self.dynamic_vbo, '2f 2f', 'aPos', 'aTex')]
        )
        self.dynamic_vao_dot = self.ctx.vertex_array(
            self.dot_prog,
            [(self.dynamic_vbo, '2f 2f', 'aPos', 'aTex')]
        )

        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # 点纹理（可选）
        self.dot_texture: Optional[moderngl.Texture] = None
        self.use_dot_texture = True  # 启用纹理模式
        self.white_threshold = 0.85  # 白边阈值

        # 背景纹理
        self.background_texture = None

        self.load_dot_texture("dog.jpg")
        self.load_background_texture("grass.jpg")

    def _handle_mouse_move(self, x, y, dx, dy):
        """鼠标移动事件（不按键时的悬停检测）"""
        ndc = screen_to_ndc(x, y, self.wnd.width, self.wnd.height)

        hover = -1
        for i, p in enumerate(self.control_points):
            px, py = p
            if (px - ndc[0]) ** 2 + (py - ndc[1]) ** 2 < 0.03 ** 2:
                hover = i
                break

        if hover != self.hover_index:
            self.hover_index = hover

    def _handle_mouse_press(self, x: float, y: float, button: int) -> None:
        """处理鼠标按下事件"""
        if not hasattr(self, 'control_points'):
            self.control_points = []

        ndc = screen_to_ndc(x, y, self.wnd.width, self.wnd.height)

        if button == 1:  # 左键：新增或拖拽控制点
            # 检查是否点击了现有控制点
            idx = self._find_closest_point(ndc)
            if idx != -1:
                # 开始拖拽
                self.is_dragging = True
                self.selected_index = idx
            else:
                # 添加新点
                self.control_points.append(ndc)
                self._save_state()
        elif button in (2, 3, 4):  # 右键 / 中键：删除最近的控制点（兼容不同后端的按钮编号）
            idx = self._find_closest_point(ndc)
            if idx != -1 and len(self.control_points) > 0:
                self.control_points.pop(idx)
                self._save_state()

    def _handle_mouse_release(self, x: float, y: float, button: int) -> None:
        """处理鼠标释放事件"""
        if button == 1:  # 左键
            self.is_dragging = False
            self.selected_index = -1
            self._save_state()

    def _handle_mouse_drag(self, x: float, y: float, dx: float, dy: float) -> None:
        """处理鼠标拖拽事件"""
        if hasattr(self, 'is_dragging') and self.is_dragging and hasattr(self,
                                                                         'selected_index') and self.selected_index != -1:
            ndc = screen_to_ndc(x, y, self.wnd.width, self.wnd.height)
            self.control_points[self.selected_index] = ndc

    def _find_closest_point(self, point: Tuple[float, float], threshold: float = 0.05) -> int:
        """找到离给定点最近的控制点索引"""
        if not hasattr(self, 'control_points') or not self.control_points:
            return -1

        closest_dist = float('inf')
        closest_idx = -1

        for i, p in enumerate(self.control_points):
            dist = (p[0] - point[0]) ** 2 + (p[1] - point[1]) ** 2
            if dist < threshold and dist < closest_dist:
                closest_dist = dist
                closest_idx = i

        return closest_idx

    def _save_state(self) -> None:
        """保存当前控制点状态到历史记录"""
        if not hasattr(self, 'history'):
            self.history = []

        # 保存当前控制点的深拷贝
        if hasattr(self, 'control_points'):
            self.history.append([(p[0], p[1]) for p in self.control_points])

    def _undo(self) -> None:
        """撤销到上一个状态"""
        if hasattr(self, 'history') and len(self.history) > 1:
            self.history.pop()  # 移除当前状态
            if self.history:  # 确保还有历史记录
                self.control_points = [list(p) for p in self.history[-1]]  # 恢复上一个状态

    def toggle_curve_type(self) -> None:
        """切换曲线类型（贝塞尔/B样条）"""
        if self.curve_type == "bezier":
            self.curve_type = "b-spline"
            print("已切换到B样条曲线")
        else:
            self.curve_type = "bezier"
            print("已切换到贝塞尔曲线")

    def load_dot_texture(self, image_path: str):
        # 处理路径
        path = Path(image_path)
        if not path.is_absolute():
            full_path = self.resource_dir / image_path
            if not full_path.exists():
                full_path = Path(image_path)
                if not full_path.exists():
                    full_path = self.resource_dir.parent / image_path
        else:
            full_path = path

        if not full_path.exists():
            print(f"找不到图片文件: {image_path} (尝试路径: {full_path})")
            self.use_dot_texture = False
            return

        # 加载图片
        img = Image.open(str(full_path)).convert('RGBA')
        img_data = np.array(img, dtype='u1')

        # 创建纹理
        self.dot_texture = self.ctx.texture(
            size=(img.width, img.height),
            components=4,
            data=img_data.tobytes()
        )
        self.dot_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.use_dot_texture = True
        print(f"成功加载点纹理: {full_path} ({img.width}x{img.height})")

    def load_background_texture(self, image_path: str):
        try:
            # 处理路径
            path = Path(image_path)
            if not path.is_absolute():
                full_path = self.resource_dir / image_path
                if not full_path.exists():
                    full_path = Path(image_path)
                    if not full_path.exists():
                        full_path = self.resource_dir.parent / image_path
            else:
                full_path = path

            if not full_path.exists():
                print(f"找不到背景图片文件: {image_path} (尝试路径: {full_path})")
                return

            # 加载图片
            img = Image.open(str(full_path)).convert('RGBA')
            img_data = np.array(img, dtype='u1')

            # 创建纹理
            self.background_texture = self.ctx.texture(
                size=(img.width, img.height),
                components=4,
                data=img_data.tobytes()
            )
            self.background_texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.background_texture.repeat_x = True
            self.background_texture.repeat_y = True
            print(f"成功加载背景纹理: {full_path} ({img.width}x{img.height})")

        except Exception as e:
            print(f"加载背景纹理时出错: {e}")
            self.background_texture = None

    def set_dot_texture_enabled(self, enabled: bool):
        if enabled and self.dot_texture is None:
            print("警告: 纹理未加载，请先调用 load_dot_texture()")
            return
        self.use_dot_texture = enabled and self.dot_texture is not None

    def set_white_threshold(self, threshold: float):
        self.white_threshold = max(0.0, min(1.0, threshold))
        print(f"白边阈值设置为: {self.white_threshold}")


    def key_event(self, key, action, modifiers):
        from moderngl_window.context.base.keys import Keys
        if action == Keys.ACTION_PRESS:
            if key == Keys.ESCAPE:
                self.wnd.close()
            elif key == Keys.BACKSPACE and self.control_points:
                self.control_points.pop()
                self._save_state()
            elif key == Keys.Z and (modifiers & Keys.MOD_CTRL):
                self._undo()
            elif key == Keys.B:
                self.toggle_curve_type()
            elif key == Keys.UP:
                self.b_spline_degree = min(5, self.b_spline_degree + 1)
                print(f"B样条次数增加到: {self.b_spline_degree}")
            elif key == Keys.DOWN:
                self.b_spline_degree = max(1, self.b_spline_degree - 1)
                print(f"B样条次数减少到: {self.b_spline_degree}")

    # ------------ 标准鼠标事件（由 moderngl_window 调用） ------------
    def mouse_position_event(self, x, y, dx, dy):
        """鼠标移动事件：用于悬停检测和拖拽"""
        # 调试输出，确认事件是否触发
        # print(f"[mouse_position_event] x={x}, y={y}, dx={dx}, dy={dy}")
        self._handle_mouse_move(x, y, dx, dy)
        if self.is_dragging:
            self._handle_mouse_drag(x, y, dx, dy)

    def mouse_press_event(self, x, y, button):
        """鼠标按下事件"""
        print(f"[mouse_press_event] x={x}, y={y}, button={button}")
        self._handle_mouse_press(x, y, button)

    def mouse_release_event(self, x, y, button):
        print(f"[mouse_release_event] x={x}, y={y}, button={button}")
        self._handle_mouse_release(x, y, button)

    def mouse_drag_event(self, x, y, dx, dy):
        self._handle_mouse_drag(x, y, dx, dy)

    def mouse_scroll_event(self, x_offset, y_offset):
        """鼠标滚轮事件，这里简单打印，可按需扩展"""
        print(f"鼠标滚轮滚动: x_offset={x_offset}, y_offset={y_offset}")

    # ------------ 渲染 ------------
    def on_render(self, time: float, frame_time: float):
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)

        # 禁用深度测试
        self.ctx.disable(moderngl.DEPTH_TEST)

        # 渲染背景
        if hasattr(self, 'background_texture') and self.background_texture:
            self.background_texture.use()
            self.basic_prog['useTexture'].value = 1  # 使用整数 1 而不是 1.0
            # 创建新的VAO用于渲染背景
            quad_vao = self.ctx.vertex_array(
                self.basic_prog,
                [(self.quad_vbo, '2f 2f', 'aPos', 'aTex')],
                self.quad_ibo
            )
            quad_vao.render()
            quad_vao.release()
            self.basic_prog['useTexture'].value = 0  # 使用整数 0 而不是 0.0

        # 绘制控制多边形
        if len(self.control_points) >= 2:
            self._draw_polyline(self.control_points, color=(1.0,0.0, 0.0))

        # 绘制控制点（软点）
        for i, p in enumerate(self.control_points):
            color = (1.0, 0.0, 0.0)
            self._draw_dot(p, size=0.09, color=color)

        # 绘制曲线
        if len(self.control_points) >= 2:
            if self.curve_type == "bezier":
                curve_points = sample_curve(self.control_points, segments=400, curve_type="bezier")
                curve_color = (1.0, 0.0, 0.0)  # 贝塞尔：偏蓝
            else:
                curve_points = sample_curve(self.control_points, segments=400, curve_type="b-spline",
                                            degree=self.b_spline_degree)
                curve_color = (1.0, 0.0, 0.0) # B 样条：偏绿
            self._draw_polyline(curve_points,color = (0.0, 0.0, 1.0))

    def _draw_polyline(self, points: List[Tuple[float, float]], color=(1.0, 0.0, 0.0)):
        n = len(points)
        arr = np.zeros((n, 4), dtype='f4')
        arr[:, 0:2] = np.array(points, dtype='f4')
        self.dynamic_vbo.orphan(len(arr) * 16)
        self.dynamic_vbo.write(arr.tobytes())

        self.basic_prog['useTexture'].value = 0
        self.basic_prog['color'].value = color
        self.dynamic_vao_basic.render(mode=moderngl.LINE_STRIP, vertices=n)

    def _draw_dot(self, center: Tuple[float, float], size: float, color=(1.0, 0.0, 0.0),use_texture=True):
        cx, cy = center
        s = size
        verts = np.array([
            cx - s, cy - s, 0.0, 0.0,
            cx + s, cy - s, 1.0, 0.0,
            cx + s, cy + s, 1.0, 1.0,
            cx - s, cy + s, 0.0, 1.0,
        ], dtype='f4')
        idx = np.array([0, 1, 2, 2, 3, 0], dtype='i4')

        vbo = self.ctx.buffer(verts.tobytes())
        ibo = self.ctx.buffer(idx.tobytes())
        vao = self.ctx.vertex_array(self.dot_prog, [(vbo, '2f 2f', 'aPos', 'aTex')], ibo)

        # 设置着色器参数
        self.dot_prog['dotColor'].value = color
        self.dot_prog['softness'].value = 0.25
        self.dot_prog['useTexture'].value = self.use_dot_texture
        self.dot_prog['whiteThreshold'].value = self.white_threshold if self.use_dot_texture else 0.0

        # 绑定纹理
        if self.use_dot_texture and self.dot_texture is not None:
            self.dot_texture.use(location=0)  # 绑定到纹理单元0
            self.dot_prog['dotTexture'].value = 0  # 告诉着色器用单元0
        else:
            self.dot_prog['useTexture'].value = 0  # 禁用纹理

        vao.render()  # 执行渲染
        vao.release()  # 释放VAO（避免内存泄漏）
        vbo.release()
        ibo.release()
        self.dot_prog['useTexture'].value = use_texture and self.use_dot_texture
        if use_texture and self.dot_texture is not None:
            self.dot_texture.use(location=0)
            self.dot_prog['dotTexture'].value = 0

if __name__ == '__main__':
    import moderngl_window as mglw
    mglw.run_window_config(CurveApp)
    print("=== 当前 CurveApp 类支持的方法 ===")
    for name, _ in inspect.getmembers(CurveApp, predicate=inspect.isfunction):
        if "mouse" in name:
            print(name)


