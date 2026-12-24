#include <stdio.h>

int main(void)
{
    int images[6][25] = {
        // Drawing 1: digit 1
        {
            0, 0, 1, 0, 0,
            0, 1, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 1, 1, 1, 0
        },

        // Drawing 2: digit 1 without the tip
        {
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 1, 1, 1, 0
        },

        // Drawing 3: digit 1 as a straight stroke
        {
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0
        },

        // Drawing 4: digit 0
        {
            0, 1, 1, 1, 0,
            0, 1, 0, 1, 0,
            0, 1, 0, 1, 0,
            0, 1, 0, 1, 0,
            0, 1, 1, 1, 0
        },

        // Drawing 5: wider digit 0
        {
            0, 1, 1, 1, 0,
            1, 0, 0, 0, 1,
            1, 0, 0, 0, 1,
            1, 0, 0, 0, 1,
            0, 1, 1, 1, 0
        },

        // Drawing 6: rounded digit 0
        {
            0, 0, 1, 0, 0,
            0, 1, 0, 1, 0,
            1, 0, 0, 0, 1,
            0, 1, 0, 1, 0,
            0, 0, 1, 0, 0
        }
    };

    float targets[6] = {1, 1, 1, 0, 0, 0};
    int numberOfExamples = 6;

    float weights[25];
    float learningRate = 0.05f;

    // 1. Set starting weights once.
    for (int i = 0; i < 25; i++)
    {
        weights[i] = 0.5f;
    }

    // 2. Train on all six pictures for 100 epochs.
    for (int epoch = 0; epoch < 100; epoch++)
    {
        for (int example = 0; example < numberOfExamples; example++)
        {
            float score = 0.0f;

            for (int i = 0; i < 25; i++)
            {
                score += images[example][i] * weights[i];
            }

            float error = targets[example] - score;

            for (int i = 0; i < 25; i++)
            {
                weights[i] += learningRate
                            * error
                            * images[example][i];
            }
        }
    }

    // 3. Check the training pictures without changing weights.
    for (int example = 0; example < numberOfExamples; example++)
    {
        float score = 0.0f;

        for (int i = 0; i < 25; i++)
        {
            score += images[example][i] * weights[i];
        }

        int prediction;

        if (score >= 0.5f)
        {
            prediction = 1;
        }
        else
        {
            prediction = 0;
        }

        printf("Example %d: target = %.0f, score = %.4f, prediction = %d\n",
               example + 1, targets[example], score, prediction);
    }
    // New pictures: do not use these in the training loop.
int testImages[2][25] = {
    // A 1 with a tip, but without the wide base
    {
        0, 0, 1, 0, 0,
        0, 1, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0
    },

    // A 0 with a different outline
    {
        0, 0, 1, 0, 0,
        0, 1, 0, 1, 0,
        0, 1, 0, 1, 0,
        0, 1, 0, 1, 0,
        0, 0, 1, 0, 0
    }
};

int testAnswers[2] = {1, 0};
int correct = 0;

printf("\nTesting unfamiliar drawings:\n");

for (int example = 0; example < 2; example++)
{
    float score = 0.0f;

    for (int i = 0; i < 25; i++)
    {
        score += testImages[example][i] * weights[i];
    }

    int prediction;

    if (score >= 0.5f)
    {
        prediction = 1;
    }
    else
    {
        prediction = 0;
    }

    if (prediction == testAnswers[example])
    {
        correct++;
    }

    printf("Test %d: answer = %d, score = %.4f, prediction = %d\n",
           example + 1, testAnswers[example], score, prediction);
}

printf("Correct: %d out of 2\n", correct);
    return 0;
}okay now next?
