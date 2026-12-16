"""最小查看器。双击无效，请在本目录下执行：python view.py"""
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path('model.xml')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print(f'geom {model.ngeom} / mesh {model.nmesh} / 面 {model.nmeshface:,}')
mujoco.viewer.launch(model, data)
