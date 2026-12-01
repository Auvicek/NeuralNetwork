using System;
using System.IO;
using System.Text.Json;

namespace neural_engine
{
    public class WeightsDto
    {
        public double[] Weights1 { get; set; }
        public double[] Biases1 { get; set; }
        public double[] Weights2 { get; set; }
        public double[] Biases2 { get; set; }
    }

    public class NeuralNetwork
    {
        private readonly int _inputSize = 784;
        private readonly int _hiddenSize = 128;
        private readonly int _outputSize = 10;

        private double[,] _weight1;
        private double[] _bias1;
        private double[,] _weight2;
        private double[] _bias2;

        public NeuralNetwork()
        {
            _weight1 = new double[_inputSize, _hiddenSize];
            _bias1 = new double[_hiddenSize];
            _weight2 = new double[_hiddenSize, _outputSize];
            _bias2 = new double[_outputSize];

            Random rnd = new Random();
            for (int i = 0; i < _inputSize; i++)
            {
                for (int j = 0; j < _hiddenSize; j++)
                {
                    _weight1[i, j] = rnd.NextDouble() - 0.5;
                }
            }

            for (int i = 0; i < _hiddenSize; i++)
            {
                for (int j = 0; j < _outputSize; j++)
                {
                    _weight2[i, j] = rnd.NextDouble() - 0.5;
                }
            }
        }

        public double[] Predict(double[] inputs)
        {
            double[] hidden = new double[_hiddenSize];
            for (int j = 0; j < _hiddenSize; j++)
            {
                double sum = _bias1[j];
                for (int i = 0; i < _inputSize; i++)
                {
                    sum += inputs[i] * _weight1[i, j];
                }
                hidden[j] = Math.Max(0, sum);
            }

            double[] outputs = new double[_outputSize];
            for (int i = 0; i < _outputSize; i++)
            {
                double sum = _bias2[i];
                for (int j = 0; j < _hiddenSize; j++)
                {
                    sum += hidden[j] * _weight2[j, i];
                }
                outputs[i] = sum;
            }

            double[] probabilities = new double[_outputSize];
            double sumExp = 0;
            for (int i = 0; i < _outputSize; i++)
            {
                probabilities[i] = Math.Exp(outputs[i]);
                sumExp += probabilities[i];
            }
            for (int i = 0; i < _outputSize; i++)
            {
                probabilities[i] /= sumExp;
            }

            return probabilities;
        }

        public void Train(double[] inputs, int correctDigit, double learningRate)
        {
            double[] hidden = new double[_hiddenSize];
            for (int j = 0; j < _hiddenSize; j++)
            {
                double sum = _bias1[j];
                for (int i = 0; i < _inputSize; i++)
                {
                    sum += inputs[i] * _weight1[i, j];
                }
                hidden[j] = Math.Max(0, sum);
            }

            double[] outputs = new double[_outputSize];
            for (int i = 0; i < _outputSize; i++)
            {
                double sum = _bias2[i];
                for (int j = 0; j < _hiddenSize; j++)
                {
                    sum += hidden[j] * _weight2[j, i];
                }
                outputs[i] = sum;
            }

            double[] probabilities = new double[_outputSize];
            double sumExp = 0;
            for (int i = 0; i < _outputSize; i++)
            {
                probabilities[i] = Math.Exp(outputs[i]);
                sumExp += probabilities[i];
            }
            for (int i = 0; i < _outputSize; i++)
            {
                probabilities[i] /= sumExp;
            }

            double[] outputErrors = new double[_outputSize];
            for (int i = 0; i < _outputSize; i++)
            {
                outputErrors[i] = probabilities[i] - (i == correctDigit ? 1.0 : 0.0);
            }

            double[] hiddenErrors = new double[_hiddenSize];
            for (int i = 0; i < _hiddenSize; i++)
            {
                double error = 0;
                for (int j = 0; j < _outputSize; j++)
                {
                    error += outputErrors[j] * _weight2[i, j];
                }
                hiddenErrors[i] = (hidden[i] > 0) ? error : 0;
            }

            for (int j = 0; j < _outputSize; j++)
            {
                _bias2[j] -= learningRate * outputErrors[j];
                for (int i = 0; i < _hiddenSize; i++)
                {
                    _weight2[i, j] -= learningRate * outputErrors[j] * hidden[i];
                }
            }

            for (int i = 0; i < _hiddenSize; i++)
            {
                _bias1[i] -= learningRate * hiddenErrors[i];
                for (int k = 0; k < _inputSize; k++)
                {
                    _weight1[k, i] -= learningRate * hiddenErrors[i] * inputs[k];
                }
            }
        }

        public void SaveWeights(string filePath)
        {
            double[] flatW1 = new double[_inputSize * _hiddenSize];
            for (int i = 0; i < _inputSize; i++)
            {
                for (int j = 0; j < _hiddenSize; j++)
                {
                    flatW1[i * _hiddenSize + j] = _weight1[i, j];
                }
            }

            double[] flatW2 = new double[_hiddenSize * _outputSize];
            for (int i = 0; i < _hiddenSize; i++)
            {
                for (int j = 0; j < _outputSize; j++)
                {
                    flatW2[i * _outputSize + j] = _weight2[i, j];
                }
            }

            var dto = new WeightsDto
            {
                Weights1 = flatW1,
                Biases1 = _bias1,
                Weights2 = flatW2,
                Biases2 = _bias2
            };

            string json = JsonSerializer.Serialize(dto);
            File.WriteAllText(filePath, json);
        }

        public void LoadWeights(string filePath)
        {
            if (!File.Exists(filePath)) return;

            string json = File.ReadAllText(filePath);
            var dto = JsonSerializer.Deserialize<WeightsDto>(json);
            if (dto == null || dto.Weights1 == null || dto.Weights2 == null) return;

            for (int i = 0; i < _inputSize; i++)
            {
                for (int j = 0; j < _hiddenSize; j++)
                {
                    _weight1[i, j] = dto.Weights1[i * _hiddenSize + j];
                }
            }

            for (int i = 0; i < _hiddenSize; i++)
            {
                for (int j = 0; j < _outputSize; j++)
                {
                    _weight2[i, j] = dto.Weights2[i * _outputSize + j];
                }
            }

            _bias1 = dto.Biases1;
            _bias2 = dto.Biases2;
        }
    }
}