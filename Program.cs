using System.Data;
using TorchSharp;


//WHat is torchSharp?
//torchSharp is a .NET library that provides access to the PyTorch machine learning framework, allowing developers to build and train neural networks using C# and F#.

int[,] maze1 = {
    //0   1   2   3   4   5   6   7   8   9   10  11
    { 0 , 0 , 0 , 0 , 0 , 2 , 0 , 0 , 0 , 0 , 0 , 0 }, //row 0
    { 0 , 1 , 1 , 1 , 1 , 1 , 1 , 1 , 1 , 1 , 1 , 0 }, //row 1
    { 0 , 1 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 1 , 1 , 0 }, //row 2
    { 0 , 1 , 1 , 0 , 1 , 1 , 1 , 1 , 0 , 1 , 1 , 0 }, //row 3
    { 0 , 0 , 0 , 0 , 1 , 1 , 0 , 1 , 0 , 1 , 1 , 0 }, //row 4
    { 0 , 1 , 1 , 1 , 1 , 1 , 0 , 1 , 1 , 1 , 1 , 0 }, //row 5
    { 0 , 1 , 1 , 1 , 1 , 1 , 0 , 1 , 1 , 1 , 1 , 0 }, //row 6
    { 0 , 1 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 1 , 1 , 0 }, //row 7
    { 0 , 1 , 0 , 1 , 1 , 1 , 1 , 1 , 0 , 1 , 1 , 0 }, //row 8
    { 0 , 1 , 0 , 1 , 0 , 0 , 0 , 1 , 0 , 1 , 1 , 0 }, //row 9
    { 0 , 1 , 1 , 1 , 0 , 1 , 1 , 1 , 0 , 1 , 1 , 0 }, //row 10
    { 0 , 0 , 0 , 0 , 0 , 1 , 0 , 0 , 0 , 0 , 0, 0 }  //row 11 (start position is (11, 5))
};

 //0  = wall
 //1  = path
 //2  = goal position

 //action and reward 

const string UP = "UP";
const string DOWN = "DOWN";
const string LEFT = "LEFT";
const string RIGHT = "RIGHT";

string [] actions = { UP, DOWN, LEFT, RIGHT };

 int [,] rewards ;

const int WALL_REWARD = -500;
const int FLOOR_REWARD = -10;
const int GOAL_REWARD = 500;

void setupRewards(int[, ] maze , int WALL_REWARD, int FLOOR_REWARD, int GOAL_REWARD)
{
    int rows = maze.GetLength(0);
    int cols = maze.GetLength(1);
    rewards = new int[rows, cols];

    for (int r = 0; r < rows; r++)
    {
        for (int c = 0; c < cols; c++)
        {
            if (maze[r, c] == 0)
            {
                rewards[r, c] = WALL_REWARD;
            }
            else if (maze[r, c] == 1)
            {
                rewards[r, c] = FLOOR_REWARD;
            }
            else if (maze[r, c] == 2)
            {
                rewards[r, c] = GOAL_REWARD;
            }
        }
    }
}


torch.Tensor qvalues;

void initializeQValues(int [,] maze)
{
    int rows = maze.GetLength(0);
    int cols = maze.GetLength(1);

     qvalues = torch.zeros(rows, cols, 4); //4 actions
}

bool hasitHitWallOrEndofMaze(int currRow, int currCol, int FLOOR_value)
{
    return rewards[currRow, currCol] != FLOOR_value;
}


long determineNextAction(int currRow, int currCol, float epsilon)
{
    Random rand = new Random();
    double randBetween0And1 = rand.NextDouble();
    long nextAction = randBetween0And1 < epsilon ? torch.argmax(qvalues[currRow, currCol]).item<long>() : rand.Next(0, 4);
    return nextAction;
}

(int , int ) moveonespace(int[,] maze , int currCol, int currRow,  long currAction)

{
    int mazeRows = maze.GetLength(0);
    int mazeCols = maze.GetLength(1);

    int nextRow = currRow;
    int nextCol = currCol;

    if(actions[currAction] == UP && currRow > 0)
    {
        nextRow--;
    }
    else if(actions[currAction] == DOWN && currRow < mazeRows - 1)
    {
        nextRow++;
    }
    else if(actions[currAction] == LEFT && currCol > 0)
    {
        nextCol--;
    }
    else if(actions[currAction] == RIGHT && currCol < mazeCols - 1)
    {
        nextCol++;
    }
    return (nextRow, nextCol);
}


void TrainModel(int [,] maze, int episodes, float learningRate, float discountFactor, float epsilon, int FLOOR_value)
{
    Random rand = new Random();
    int rows = maze.GetLength(0);
    int cols = maze.GetLength(1);

    for (int episode = 0; episode < episodes; episode++)
    {

        Console.WriteLine($"Starting episode {episode + 1}");
        int currRow = rows - 1;
        int currCol = 5;

        while (!hasitHitWallOrEndofMaze(currRow, currCol, FLOOR_value))
        {
            long currAction = determineNextAction(currRow, currCol, epsilon);
            (int nextRow, int nextCol) = moveonespace(maze, currCol, currRow, currAction);

            int reward = rewards[nextRow, nextCol];

            float maxFutureQ = torch.max(qvalues[nextRow, nextCol]).item<float>();
            float currentQ = qvalues[currRow, currCol, currAction].item<float>();

            float newQ = currentQ + learningRate * (reward + discountFactor * maxFutureQ - currentQ);
            qvalues[currRow, currCol, currAction] = newQ;

            currRow = nextRow;
            currCol = nextCol;
        }
        Console.WriteLine($"Episode {episode + 1} completed.");
    }
    Console.WriteLine("Training completed.");
}


List<int[]> navigateMaze(int[,] maze, int startRow, int startCol, int FLOOR_value, int wall_value)
{
    List<int[]> path = new List<int[]>();
    if(hasitHitWallOrEndofMaze(startRow, startCol, FLOOR_value))
    {
        Console.WriteLine("Starting position is invalid (either wall or goal).");
        return path;
    }
    else
    {
        int currRow = startRow;
        int currCol = startCol;
        path.Add(new int[] { currRow, currCol });

        while (!hasitHitWallOrEndofMaze(currRow, currCol, FLOOR_value))
        {
            int nextAction = (int ) determineNextAction(currRow, currCol, 1.0f); //always exploit
            (int nextRow, int nextCol) = moveonespace(maze, currCol, currRow, nextAction);
            currRow = nextRow;
            currCol = nextCol;

            if(rewards[currRow, currCol] != wall_value)
            {
                
                path.Add(new int[] { currRow, currCol });
            }
            else
            {
                Console.WriteLine("Hit a wall, stopping navigation.");
                continue;
            }
        }

    }

    int moveCount = 1;
    for(int i = 0; i < path.Count; i++)
    {
        Console.WriteLine($"Move {moveCount}: ({path[i][0]}, {path[i][1]})");
        moveCount++;
    }

    return path;
}


const int EPISODES = 1500;
const float LEARNING_RATE = 0.9f;
const float DISCOUNT_FACTOR = 0.8f;
const float EPSILON = 0.95f;
const int START_ROW = 11;
const int START_COL = 5;

setupRewards(maze1, WALL_REWARD, FLOOR_REWARD, GOAL_REWARD);
initializeQValues(maze1);
TrainModel(maze1, EPISODES, LEARNING_RATE, DISCOUNT_FACTOR, EPSILON, FLOOR_REWARD);
var pathTaken = navigateMaze(maze1, START_ROW, START_COL, FLOOR_REWARD, WALL_REWARD);
Console.WriteLine("Path taken through the maze:");


