# Note: set a held cup down on a surface (from the scripted runs of 2026-12-07)

- Measure the target surface with locate(): the middle of the green coaster, the top of the scale, or the drip tray
  under the spout. Use the surface height for the cup's bottom.
- The cup's axis is 4.8 cm in front of the grasp point along the fingers, and its bottom is 3.5 cm below the grasp
  point (red mug held 2.6 cm below its 6.1 cm rim).
- Carry with move_to at 8 cm/s or less (5 cm/s for carries over 15 cm, 4 cm/s while turning the hand), the cup's
  bottom 10 cm above the target surface, then lower at 3 cm/s until the bottom is about 6 mm above the surface.
  "stopped_short" while lowering means the cup touched: that is fine. (With 4 cm the carried mug hit the 5.4 cm cream
  mug on the way to the scale.)
- set_gripper(1), then pull the hand back 7 cm along the fingers: move_grasp_point(dz_cm=7, frame="gripper").
- Result in 7 runs: the cup stood upright 0.36 to 0.72 cm from the target.
- The scale (right side of the table) is reachable for the right arm with the fingers turned about 30 degrees to the
  right. Lift and carry there with move_to only; carries made of single move_grasp_point steps lost the cup.
- On the scale "stopped_short" is not the cup touching. In all 32 scripted scale runs (2026-12-07) the right hand,
  coming from the robot's side, met the paper cup that stands left of the scale about 7 cm above the scale top. The
  mug dropped onto the scale when the gripper opened (it stood every time), and the paper cup was knocked over (30 to
  83 degrees). Lowering in 1 cm steps did not help. Nothing tried so far avoids it.
