// Dump the REAL game's maze for a seed - ground truth for Python parity.
// Run: bun tests/dump_maze.ts <seed> [slabCount] [pillarChance]
import { Maze, SIZE } from "../../backrooms/src/world/maze";

const seed = Number(process.argv[2] ?? 1234);
const slabCount = process.argv[3] ? Number(process.argv[3]) : undefined;
const pillarChance = process.argv[4] ? Number(process.argv[4]) : undefined;

const maze = new Maze(seed, { slabCount, pillarChance });
console.log(
  JSON.stringify({
    seed,
    size: SIZE,
    grid: Array.from(maze.grid),
    spawn: maze.spawn,
    exit: maze.exit,
    exitFacing: maze.exitFacing,
  }),
);
