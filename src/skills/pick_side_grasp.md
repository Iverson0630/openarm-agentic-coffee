# Note: pick up a cup with a side grasp (from the scripted runs of 2026-12-07, 7 of 8 pick-and-place runs)

- Hold the cup from the robot's side with the fingers horizontal and pointing away from the robot, the pinch axis
  level. Put the grasp point 4.8 cm before the cup's axis (toward the robot) and 2.6 cm below the rim. The cup's axis
  then sits between the finger pads. With the handle turned away from the robot this held every time.
- Measure the cup: locate() the left end and the right end of the rim in the head picture. The axis is their middle,
  the rim height is their mean height (+3 mm). Expect a few cm of error in all three coordinates.
- The points must sit on the top edge of the rim. In one run (2026-12-07) they sat 2.3 cm lower on the cup's side, the
  grasp went 2.3 cm too low and the cup was lost on the carry. skill_pick now also measures where the cup meets the
  table, refuses rim points less than 3 cm above it, and takes the grasp height from the table and the cup's height.
- Use the arm on the cup's side (y >= 0: left arm).
- Moves that worked, all with move_to: open gripper and go to 8 cm behind the grasp pose (10 cm/s) with rpy_deg that
  turns the fingers forward (from the start pose: left arm [-19.4, 63.5, -16.4], right arm [19.4, 63.5, 16.4]); move
  in to the grasp pose (4 cm/s); set_gripper(0) - expect "HOLDING ... fingers stopped at about 0.4"; lift 6 cm
  (move_to z, 6 cm/s).
- If the planner refuses a pose, turn the fingers 20 or 35 degrees to the left or right (rpy_deg yaw) and try again;
  a refusal moves nothing. If a 6 cm lift is refused, lift 3 cm.
- Do not carry a held cup with a chain of move_grasp_point steps: it moves the joints at the speed cap, and such
  carries lost the cup (held only by friction) in 3 of 4 tests. move_to and execute_trajectory keep to the speed you
  give (max 15 cm/s).
- If set_gripper says "closed on nothing", open, back off and go 1.2 cm deeper.
