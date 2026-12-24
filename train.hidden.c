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
    // Initialise ONCE, before reading any training pictures.
   int loadStatus = loadModel();

if (loadStatus == 1)
{
    printf("Loaded saved model. Continuing training...\n");
}
else if (loadStatus == 0)
{
    initialiseWeights();
    printf("No saved model found. Starting fresh...\n");
}
else
{
    return 1;
}

    FILE *imageFile = fopen(
        "mnist/train-images.idx3-ubyte", "rb"
    );

    FILE *labelFile = fopen(
        "mnist/train-labels.idx1-ubyte", "rb"
    );

    if (imageFile == NULL || labelFile == NULL)
    {
        printf("Could not open the training files.\n");

        if (imageFile != NULL)
            fclose(imageFile);

        if (labelFile != NULL)
            fclose(labelFile);

        return 1;
    }

    // Skip the standard MNIST training-file headers.
    if (fseek(imageFile, 16, SEEK_SET) != 0 ||
        fseek(labelFile, 8, SEEK_SET) != 0)
    {
        printf("Could not skip the headers.\n");
        fclose(imageFile);
        fclose(labelFile);
        return 1;
    }

    unsigned char pixels[PIXELS];
    unsigned char label;

    float inputs[PIXELS];
    float hiddenOutputs[HIDDEN];
    float scores[DIGITS];

    float outputErrors[DIGITS];
    float hiddenErrors[HIDDEN];

    float learningRate = 0.001f;
    double totalLoss = 0.0;
    int correct = 0;

    // This count is for the standard MNIST training files.
    int numberOfExamples = 60000;

    for (int example = 0; example < numberOfExamples; example++)
    {
        // 1. Read the next picture and its matching label.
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
            printf("Invalid or incomplete example %d.\n", example + 1);
            fclose(imageFile);
            fclose(labelFile);
            return 1;
        }

        // 2. Convert brightness values to black-and-white inputs.
        for (int i = 0; i < PIXELS; i++)
        {
            inputs[i] = (pixels[i] >= 128) ? 1.0f : 0.0f;
        }

        // 3. Forward pass using the current weights.
        calculateHidden(inputs, hiddenOutputs);
        calculateOutputs(hiddenOutputs, scores);

        int prediction = 0;
        float exampleLoss = 0.0f;

        // 4. Calculate ALL output errors.
        for (int k = 0; k < DIGITS; k++)
        {
            float target = (k == label) ? 1.0f : 0.0f;

            outputErrors[k] = target - scores[k];

            exampleLoss += 0.5f
                         * outputErrors[k]
                         * outputErrors[k];

            if (scores[k] > scores[prediction])
            {
                prediction = k;
            }
        }

        // Stop if calculations become infinity or NaN.
        if (!isfinite(exampleLoss))
        {
            printf("Numerical error at example %d.\n", example + 1);
            fclose(imageFile);
            fclose(labelFile);
            return 1;
        }

        totalLoss += exampleLoss;

        if (prediction == label)
        {
            correct++;
        }

        // 5. Calculate ALL hidden feedback before updating weights.
        for (int j = 0; j < HIDDEN; j++)
        {
            float feedback = 0.0f;

            for (int k = 0; k < DIGITS; k++)
            {
                feedback += outputWeights[k][j] * outputErrors[k];
            }

            hiddenErrors[j] =
                (hiddenOutputs[j] > 0.0f) ? feedback : 0.0f;
        }

        // 6. Update output-layer weights and biases.
        for (int k = 0; k < DIGITS; k++)
        {
            for (int j = 0; j < HIDDEN; j++)
            {
                outputWeights[k][j] += learningRate
                                    * outputErrors[k]
                                    * hiddenOutputs[j];
            }

            outputBiases[k] += learningRate * outputErrors[k];
        }

        // 7. Update hidden-layer weights and biases.
        for (int j = 0; j < HIDDEN; j++)
        {
            for (int i = 0; i < PIXELS; i++)
            {
                hiddenWeights[j][i] += learningRate
                                    * hiddenErrors[j]
                                    * inputs[i];
            }

            hiddenBiases[j] += learningRate * hiddenErrors[j];
        }

        // Print a progress report every 1,000 pictures.
        if ((example + 1) % 1000 == 0)
        {
            printf("Processed %d/%d | Accuracy: %.2f%% | Mean loss: %.6f\n",
                   example + 1,
                   numberOfExamples,
                   100.0 * correct / (example + 1),
                   totalLoss / (example + 1));
        }
    }

    fclose(imageFile);
    fclose(labelFile);

    printf("\nFinished one training epoch.\n");
printf("Training-pass accuracy: %.2f%%\n",
       100.0 * correct / numberOfExamples);

if (!saveModel())
{
    return 1;
}

printf("Saved learning to hidden_model.bin\n");

return 0;
    return 0;
}