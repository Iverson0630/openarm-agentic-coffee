# Scene card: coffee corner (simulation)

What is on the table and what it looks like. It holds no positions: things can stand elsewhere from run to run, so
find them in the head picture and measure them with locate() or let the skills measure them. The pictures named in
brackets come with the scene_card tool.

## Coffee machine
A black machine standing on the table, usually at the robot's front left (it can be moved or turned a little).
- Controls [panel]: three in a row at the top of the machine's front: a small flat button on the left, the round
  start button in the middle, and a flat button on the right with a small light just right of it. In the head
  picture the left one is often hidden behind the robot's left hand, so the round button can look like the leftmost.
- Start button: the round grey button with a ring around a cup icon. It is the only control that starts the machine.
  Push it about 2 mm in with a fingertip, then pull back. The flat buttons beside it are not the start button.
- The small light: red while the machine is idle, green while it brews. It is not a button.
- Spout [spout_tray]: two small outlets under the top part of the machine. The coffee runs from there.
- Drip tray [spout_tray]: the grey grille at the bottom of the machine's front, under the spout. A cup stands on it to
  catch the coffee.
- Brewing takes about 10 s. The coffee goes into the cup that stands on the drip tray under the spout, or into the
  tray if no cup is there. In the pictures the coffee shows as a brown level rising in the cup.

## Cups and other objects
- Mugs [mugs]: a red mug (red outside, white inside) and a cream-coloured mug, each with a handle. The skills measure
  their size.
- Paper cup: a tall white paper cup. It is light and easily knocked over.
- Milk pitcher: a white jug with a black handle.
- Pocket scale [scale]: a small black digital scale lying on the table; a cup stands on its flat top. read_scale gives
  its reading in grams.
- Electric kettle: a dark kettle at the back.
- Serving coaster [coaster]: a flat pale-green disk lying on the table. "Serve on the coaster" means set the cup down on
  it, upright.

## Sensors of this scene
- read_scale: the pocket scale's reading in grams.

## How a coffee is made here
Put the cup on the drip tray under the spout, press the start button once, wait about 10 s (the light turns green,
then red again), then take the cup off the tray and set it where it was asked for.
