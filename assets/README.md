# Assets

- `openarm_v2_bimanual/` is the OpenArm v2 bimanual robot as USD, converted from enactic/openarm_description v2.0
  (Apache-2.0) with `scripts/convert_v2_usd.py`.
- `lightwheel_coffee/` is where the Lightwheel coffee assets go (not in git). Fetch them with
  `scripts/download_lw_coffee_assets.py`, or point `LW_COFFEE_ASSETS` at a folder that already holds them.
  The scene needs these seven.

  | folder | asset |
  |---|---|
  | `coffee_machine/` | `CoffeeMachine047` |
  | `electric_kettle/` | `ElectricKettle003` |
  | `mug/` | `Mug025`, `Mug026` |
  | `pitcher/` | `Pitcher026` |
  | `paper_cup/` | `PaperCup002` |
  | `digital_scale/` | `DigitalScale013` |
