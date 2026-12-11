# Note: press the coffee machine's start button (from the scripted runs of 2026-12-07 and 2026-12-08)

- Which button. At the top of the machine's front the head picture shows two controls. The start button is the left
  one: round, a grey ring with a cup icon, at about 0.10 of the picture width and 0.15 of its height. The right one is
  a flat horizontal bar (about 0.16 to 0.20 of the width). The machine's light sits at the right end of that bar: red
  while idle, green while brewing. The light is not a button and it is not next to the start button. In the head
  picture the start button is about 0.13 picture widths left of the light; in the robot frame about 7 cm to the
  robot's left of it (start button near y 0.31 m, bar near y 0.24 to 0.27 m).
- In the LLM run of 2026-12-08, 3 of 5 first presses went to the bar next to the light. skill_press now refuses a
  point less than 0.095 picture widths left of the light (or right of it) before anything moves.
- It moves 2 mm and needs about 1.2 N. The machine starts when it is pushed in at least 1.5 mm.
- Close the gripper first and press with the closed fingertips, which are 6 cm beyond the grasp point along the
  fingers. Use the left arm.
- A straight press is out of reach. What worked: fingers pointing 5 degrees up and 20 degrees to the left; move_to the
  grasp point to 11 cm before the button along that direction (with rpy_deg), then move_grasp_point(dz_cm=-6,
  frame="gripper") - expect "stopped_short" about 3 cm short (contact) - then back along the fingers.
- If the hand is blocked (stopped_short far from the target, or on the way back), stop. Do not drive the arm toward
  the machine with move_to or move_joints: in the LLM run of 2026-12-08 that jammed the hand into the machine 4 times.
  Back it off along the fingers in small steps (move_grasp_point dz_cm 2, frame gripper) and look at the pictures.
  skill_press does this itself and presses at most 3 times per call.
- With locate() exact this started the machine 6 of 6 times. The button is 1.7 cm wide, so a measurement off by more
  than about 0.7 cm misses (0 of 3 at 1 cm error). Look at the head picture for the green light after the press; if
  it is off, use the left wrist picture to see where the fingertips touched and press again 1 cm beside it.
