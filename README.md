# Robot arm

[Polski](README.pl.md)

A robot arm nobody taught how to grasp. It worked it out by itself, by trial and error, in a simulation. Hand it a toy and it will take it from your hand. Pull the toy out of its gripper, push the arm aside, make everything slippery, and watch what it does.

It runs in the browser: real physics (MuJoCo compiled to WebAssembly) and a neural network in plain JavaScript. The interface is in Polish.

**Play:** https://byterpp.github.io/ramie-robota/

![The arm putting toys into the box](docs/praca.jpg)

## What you can do

- **Hand over a toy:** grab any toy with the mouse or a finger and hold it in the air. The arm reaches for it, and your hand lets go when it feels a grip.
- **Get in the way:** snatch the toy, shove the arm, make the toys slippery or four times heavier.
- **Turn back time:** a slider swaps the network for one from an earlier stage of learning, from blind twitching to a tidy table.
- **Read its mind:** the graph of confidence is the network's own guess of how well things will go. It drops the moment you interfere.

![A toy handed over in the air](docs/podanie.jpg)

## Results

| Practice | Delivered in peace | With interference |
|---|---|---|
| nothing | 0% | 0% |
| 4 days | 10% | 8% |
| 6 days | 41% | 35% |
| 10 days | 92% | 85% |
| 25 days | 95% | 93% |
| 69 days | 96% | 95% |

One attempt: a random toy, on the table or held out by a hand, has to be brought to a random place within 8 seconds. With interference, a hand snatches toys and pushes hit the arm. 2,048 attempts for every number, the same ones for every stage.

## How it learned

| Part | Solution |
|---|---|
| Simulation | 8,192 arms at once on one graphics card with MuJoCo Warp, about 200 thousand decisions a second including learning |
| Algorithm | PPO written from scratch in PyTorch, 300 million decisions, which is 69 days of practice squeezed into 24 minutes on an RTX 4070 SUPER |
| Network | Two networks with three hidden layers (256, 256, 128): one moves seven joints and the gripper 50 times a second, the other judges the situation |
| What it sees | Joint angles, and the position, shape and speed of the toy. Orientation is described so that a cube turned by 90 degrees is the same cube |
| Variety | Every toy differs in size, weight and friction, so the network has never seen the ones on the page |
| Trouble | Snatching and pushes come gradually, only when the arm copes with what it already has |
| Same in the browser | Training and the page use the same version of MuJoCo and the same scene file. Tests compare every number the network receives and returns |

### What went wrong on the way

- **Cheating.** At first a grasp meant "the fingers cannot close". The arm learned to jam its fingers against the table and collected the reward for nothing. Now the gap between the fingers has to match the width of the toy.
- **Hovering.** Holding a toy next to the goal paid better than finishing. A delivery now pays more than waiting for ever.
- **Pressing down.** When motor commands added up over time, the arm pushed toys into the table with full force, where a small change of command changes nothing, and never discovered lifting. With commands relative to the present position it learned to lift within two minutes.
- **Counting on the table.** Toys held in the air came in only after the arm had mastered the table, and it dived past them: in browser physics it took 26 of 60. Offered from the first day of a new training, they are no trouble: 60 of 60.
- **Too fast.** The first good network put away eight toys in 13 seconds and nobody could join in. Fast joints now cost, though only after the arm has learned the job, and it takes a breath between toys.

**Simplifications:** the arm knows where toys are, it does not look at them with a camera. A simple rule picks the next toy and opens the gripper over the box; reaching, grasping, carrying and recovering are up to the network. It has never been tried on a real robot.

## Run it

```
npm install
npm run dev            # development server
npm test               # 16 tests: the network and the whole robot with physics, in Node
npm run test:browser   # the real page with a real mouse, needs Chrome
npm run build
```

Training needs an NVIDIA card and Python 3.11 or newer:

```
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
python -m trening.train --steps 300e6 --out runs/main
python -m trening.evaluate runs/main
python -m trening.export runs/main
pytest                 # 19 tests, also GPU physics against ordinary MuJoCo
```

MIT licence. The arm is a Franka Emika Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, see [NOTICE](NOTICE)), with simplified shapes. Libraries: [MuJoCo](https://mujoco.org) and MuJoCo Warp (Apache 2.0), [three.js](https://threejs.org) (MIT). Typeface: [Nunito](https://fonts.google.com/specimen/Nunito) (OFL).
