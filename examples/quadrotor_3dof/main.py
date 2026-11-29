import jax
jax.config.update("jax_enable_x64", True)
from trajopt.trajectory_analyzer import TrajectoryAnalyzer

traj = TrajectoryAnalyzer("config.yaml")

traj.solve()
traj.analyze()
traj.plot()
