#include <stdio.h>

int main(void)
{
    int image[5][5] = {
        {0, 0, 1, 0, 0},
        {0, 1, 1, 0, 0},
        {0, 0, 1, 0, 0},
        {0, 0, 1, 0, 0},
        {0, 1, 1, 1, 0}
    };

    for (int row = 0; row < 5; row++)
    {
        for (int col = 0; col < 5; col++)
        {
            if (image[row][col] == 1)
                printf("# ");
            else
                printf("  ");
        }

        printf("\n");
    }
    int inputs[25];
int index = 0;

for (int row = 0; row < 5; row++)
{
    for (int col = 0; col < 5; col++)
    {
        inputs[index] = image[row][col];
        index++;
    }
}

printf("Network inputs:\n");

for (int i = 0; i < 25; i++)
{
    printf("%d ", inputs[i]);
}

printf("\n");

float weights[25];

for (int i = 0; i < 25; i++)
{
    weights[i] = 0.5f;
}

float score = 0.0f;

for (int i = 0; i < 25; i++)
{
    score = score + inputs[i] * weights[i];
}

printf("\nNeuron score: %.2f\n", score);



// Set starting weights once, before training.
for (int i = 0; i < 25; i++)
{
    weights[i] = 0.5f;
}

float target = 1.0f;
float learningRate = 0.1f;

for (int step = 0; step < 10; step++)
{
    // Calculate the score using the current weights.
    float score = 0.0f;

    for (int i = 0; i < 25; i++)
    {
        score += inputs[i] * weights[i];
    }

    float error = target - score;

    printf("Step %d: score = %.4f, error = %.4f\n",
           step + 1, score, error);

    // Adjust the weights for the next step.
    for (int i = 0; i < 25; i++)
    {
        weights[i] += learningRate * error * inputs[i];
    }
}

    return 0;
}