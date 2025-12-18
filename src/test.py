import moderngl_window as mglw
from moderngl_window import WindowConfig
from moderngl_window.window.glfw import Window  # ✅ 正确路径

class CurveApp(WindowConfig):
    title = "Test Mouse"
    gl_version = (3, 3)
    resizable = True

    def mouse_press_event(self, x, y, button):
        print(f"Mouse pressed: x={x}, y={y}, button={button}")

    def mouse_release_event(self, x, y, button):
        print(f"Mouse released: x={x}, y={y}, button={button}")

    def mouse_position_event(self, x, y, dx, dy):
        print(f"Mouse moved: x={x}, y={y}, dx={dx}, dy={dy}")


if __name__ == "__main__":
    # 指定 GLFW 后端
    mglw.run_window_config(CurveApp, wnd_cls=Window)
