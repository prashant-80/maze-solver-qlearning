# Maze Solver using Q-Learning

A C# console application that uses reinforcement learning (Q-Learning) to solve a maze. Built with TorchSharp for tensor operations.

## Features

- Q-Learning algorithm implementation
- TorchSharp integration for tensor computations
- Maze navigation from start to goal
- Training visualization with episodes

## Requirements

- .NET 10.0
- TorchSharp-cpu

## Running the Application

```bash
dotnet restore
dotnet run
```

## How It Works

The program trains an AI agent using Q-Learning to navigate through a maze:
- Start position: (11, 5)
- Goal position: (0, 5)
- Trains for 1500 episodes
- Uses epsilon-greedy exploration strategy

## Maze Legend

- `0` = Wall
- `1` = Path
- `2` = Goal
