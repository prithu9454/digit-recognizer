           #include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <errno.h>

#define PIXELS 784
#define HIDDEN 64
#define DIGITS 10

// Each hidden neuron receives all 784 pixels.
float hiddenWeights[HIDDEN][PIXELS];
float hiddenBiases[HIDDEN];

// Each output neuron receives all 64 hidden outputs.
float outputWeights[DIGITS][HIDDEN];
float outputBiases[DIGITS];

void initialiseWeights(void)

{
    srand(42);

    float hiddenLimit = sqrtf(6.0f / PIXELS);
    float outputLimit = sqrtf(6.0f / HIDDEN);

    for (int j = 0; j < HIDDEN; j++)
    {
        hiddenBiases[j] = 0.0f;

        for (int i = 0; i < PIXELS; i++)
        {
            float r = (float)rand() / RAND_MAX;

            hiddenWeights[j][i] =
                (2.0f * r - 1.0f) * hiddenLimit;
        }
    }
//hii wasuups whayt vare yopu doind 
//prithu psanfdey 
    for (int k = 0; k < DIGITS; k++)
    {
        outputBiases[k] = 0.0f;

        for (int j = 0; j < HIDDEN; j++)
        {
            float r = (float)rand() / RAND_MAX;

            outputWeights[k][j] =
                (2.0f * r - 1.0f) * outputLimit;
        }
    }
}
void calculateHidden(float inputs[], float hiddenOutputs[])
{
    for (int j = 0; j < HIDDEN; j++)
    {
        float total = hiddenBiases[j];

        for (int i = 0; i < PIXELS; i++)
        {
            total += inputs[i] * hiddenWeights[j][i];
        }

        if (total > 0.0f)
        {
            hiddenOutputs[j] = total;
        }
        else
        {
            hiddenOutputs[j] = 0.0f;
        }
    }
}
void calculateOutputs(float hiddenOutputs[], float scores[])
{
    for (int k = 0; k < DIGITS; k++)
    {
        float total = outputBiases[k];

        for (int j = 0; j < HIDDEN; j++)
        {
            total += hiddenOutputs[j] * outputWeights[k][j];
        }

        scores[k] = total;
    }
}
int saveModel(void)
{
    FILE *file = fopen("hidden_model.bin", "wb");

    if (file == NULL)
    {
        perror("Could not open model for saving");
        return 0;
    }

    int success =
        fwrite(hiddenWeights, sizeof(hiddenWeights), 1, file) == 1 &&
        fwrite(hiddenBiases, sizeof(hiddenBiases), 1, file) == 1 &&
        fwrite(outputWeights, sizeof(outputWeights), 1, file) == 1 &&
        fwrite(outputBiases, sizeof(outputBiases), 1, file) == 1;

    int closeResult = fclose(file);

    if (!success || closeResult != 0)
    {
        printf("Saving failed. The model file may be incomplete.\n");
        return 0;
    }

    return 1;
}
int loadModel(void)
{
    FILE *file = fopen("hidden_model.bin", "rb");

    if (file == NULL)
    {
        if (errno == ENOENT)
        {
            return 0; // No saved model exists yet.
        }

        perror("Could not open saved model");
        return -1;
    }

    int success =
        fread(hiddenWeights, sizeof(hiddenWeights), 1, file) == 1 &&
        fread(hiddenBiases, sizeof(hiddenBiases), 1, file) == 1 &&
        fread(outputWeights, sizeof(outputWeights), 1, file) == 1 &&
        fread(outputBiases, sizeof(outputBiases), 1, file) == 1;

    // Our file should end after these four arrays.
    int extraByte = fgetc(file);
    int readError = ferror(file);

    fclose(file);

    if (!success || extraByte != EOF || readError)
    {
        printf("Saved model is incomplete or has an unexpected size.\n");
        return -1;
    }

    return 1;
}
int main(void)
{
    // 1. Load the trained weights and biases.
    int loadStatus = loadModel();

    if (loadStatus != 1)
    {
        printf("Testing requires a valid hidden_model.bin.\n");
        printf("Run the training program and save its model first.\n");
        return 1;
    }

    printf("Loaded trained model. Starting test...\n");

    // 2. Open the TEST pictures and labels.
    FILE *imageFile = fopen(
    "mnist/t10k-images.idx3-ubyte", "rb"
);

FILE *labelFile = fopen(
    "mnist/t10k-labels.idx1-ubyte", "rb"
);

    if (imageFile == NULL || labelFile == NULL)
    {
        printf("Could not open the test files. Check their paths.\n");

        if (imageFile != NULL)
            fclose(imageFile);

        if (labelFile != NULL)
            fclose(labelFile);

        return 1;
    }

    // Skip the standard MNIST headers.
    if (fseek(imageFile, 16, SEEK_SET) != 0 ||
        fseek(labelFile, 8, SEEK_SET) != 0)
    {
        printf("Could not skip the test-file headers.\n");
        fclose(imageFile);
        fclose(labelFile);
        return 1;
    }

    unsigned char pixels[PIXELS];
    unsigned char label;

    float inputs[PIXELS];
    float hiddenOutputs[HIDDEN];
    float scores[DIGITS];

    int correct = 0;
    int numberOfExamples = 10000;

    for (int example = 0; example < numberOfExamples; example++)
    {
        // 3. Read one test picture and its correct answer.
        size_t pixelsRead = fread(
            pixels, 1, PIXELS, imageFile
        );

        size_t labelsRead = fread(
            &label, 1, 1, labelFile
        );

        if (pixelsRead != PIXELS ||
            labelsRead != 1 ||
            label >= DIGITS)
        {
            printf("Invalid or incomplete test example %d.\n",
                   example + 1);

            fclose(imageFile);
            fclose(labelFile);
            return 1;
        }

        // 4. Prepare pixels exactly as we did during training.
        for (int i = 0; i < PIXELS; i++)
        {
            inputs[i] = (pixels[i] >= 128) ? 1.0f : 0.0f;
        }

        // 5. Calculate scores. No weight updates.
        calculateHidden(inputs, hiddenOutputs);
        calculateOutputs(hiddenOutputs, scores);

        int prediction = 0;

        for (int k = 0; k < DIGITS; k++)
        {
            if (!isfinite(scores[k]))
            {
                printf("Invalid score at test example %d.\n",
                       example + 1);

                fclose(imageFile);
                fclose(labelFile);
                return 1;
            }

            if (scores[k] > scores[prediction])
            {
                prediction = k;
            }
        }

        // 6. Compare the prediction with the supplied answer.
        if (prediction == label)
        {
            correct++;
        }

        // Show individual results for the first ten pictures.
        if (example < 10)
        {
            printf("Picture %d: predicted %d, correct answer %u\n",
                   example + 1, prediction, (unsigned int)label);
        }

        if ((example + 1) % 1000 == 0)
        {
            printf("Tested %d / %d pictures\n",
                   example + 1, numberOfExamples);
        }
    }

    fclose(imageFile);
    fclose(labelFile);

    printf("\nCorrect: %d / %d\n", correct, numberOfExamples);
    printf("Incorrect: %d\n", numberOfExamples - correct);
    printf("TEST accuracy: %.2f%%\n",
           100.0 * correct / numberOfExamples);

    return 0;
}