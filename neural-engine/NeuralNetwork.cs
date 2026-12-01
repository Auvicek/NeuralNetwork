using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace neural_engine
{
    public class ConvLayerDto
    {
        public int InChannels { get; set; }
        public int OutChannels { get; set; }
        public int KernelSize { get; set; } = 3;
        public int Padding { get; set; } = 1;
        public double[] Weights { get; set; } = Array.Empty<double>();
        public double[] Biases { get; set; } = Array.Empty<double>();
    }

    public class WeightsDto
    {
        public string? ModelType { get; set; } // "cnn" or "mlp"
        public int[]? LayerSizes { get; set; } // For MLP or dense tail
        public string[]? Labels { get; set; }
        public ConvLayerDto[]? ConvLayers { get; set; }
        public double[][]? Weights { get; set; }
        public double[][]? Biases { get; set; }

        // Legacy 2-layer MLP support
        public double[]? Weights1 { get; set; }
        public double[]? Biases1 { get; set; }
        public double[]? Weights2 { get; set; }
        public double[]? Biases2 { get; set; }
    }

    public class CustomSample
    {
        public string Label { get; set; } = string.Empty;
        public double[] Pixels { get; set; } = Array.Empty<double>();
    }

    public class NetworkVisualizationSnapshot
    {
        public string ModelType { get; set; } = "cnn";
        public string[] Labels { get; set; } = Array.Empty<string>();
        public double[] Input28x28 { get; set; } = Array.Empty<double>();
        public List<double[]> Conv1FeatureMaps { get; set; } = new();
        public double[][] DenseActivations { get; set; } = Array.Empty<double[]>();
        public double[,]? LastDenseWeights { get; set; }
        public double[,]? PrevDenseWeights { get; set; }
    }

    public class NeuralNetwork
    {
        public static readonly string[] DefaultLabels =
        {
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
            "U", "V", "W", "X", "Y", "Z",
            "+", "-", "*", "/"
        };

        private sealed class ConvLayerState
        {
            public int InChannels;
            public int OutChannels;
            public int KernelSize = 3;
            public int Padding = 1;
            public double[] Weights = Array.Empty<double>();
            public double[] Biases = Array.Empty<double>();
            public double[] MWeights = Array.Empty<double>();
            public double[] VWeights = Array.Empty<double>();
            public double[] MBiases = Array.Empty<double>();
            public double[] VBiases = Array.Empty<double>();
        }

        private sealed class DenseLayerState
        {
            public int FanIn;
            public int FanOut;
            public double[,] Weights = new double[0, 0];
            public double[] Biases = Array.Empty<double>();
            public double[,] MWeights = new double[0, 0];
            public double[,] VWeights = new double[0, 0];
            public double[] MBiases = Array.Empty<double>();
            public double[] VBiases = Array.Empty<double>();
        }

        public string ModelType { get; private set; } = "cnn";
        public string[] Labels { get; private set; }
        public int InputSize => 784;
        public int OutputSize => Labels.Length;

        public string ArchitectureSummary => ModelType == "cnn"
            ? $"CNN (Conv16 → Pool → Conv32 → Pool → {string.Join(" → ", _denseLayers.Select(d => d.FanOut))})"
            : $"MLP ({string.Join(" → ", new[] { InputSize }.Concat(_denseLayers.Select(d => d.FanOut)))})";

        private readonly List<ConvLayerState> _convLayers = new();
        private readonly List<DenseLayerState> _denseLayers = new();
        private readonly List<(double[] Input, int LabelIndex)> _replayBuffer = new();
        private const int MaxReplayBufferSize = 500;
        private readonly Random _rng = new();
        private int _adamStep = 0;

        // Cached visualization state from the most recent forward pass
        private double[] _lastFeatureMap = new double[784];
        private double[] _lastInput = new double[784];
        private List<double[]> _lastConv1Maps = new();
        private double[][] _lastDenseActivations = Array.Empty<double[]>();

        public NeuralNetwork()
        {
            Labels = (string[])DefaultLabels.Clone();
            InitializeDefaultCnn();
        }

        private void InitializeDefaultCnn()
        {
            ModelType = "cnn";
            _convLayers.Clear();
            _denseLayers.Clear();
            _adamStep = 0;

            _convLayers.Add(CreateConvLayer(1, 16));
            _convLayers.Add(CreateConvLayer(16, 32));
            _denseLayers.Add(CreateDenseLayer(7 * 7 * 32, 128, isOutput: false));
            _denseLayers.Add(CreateDenseLayer(128, Labels.Length, isOutput: true));
        }

        private void InitializeMlp(int[] layerSizes)
        {
            ModelType = "mlp";
            _convLayers.Clear();
            _denseLayers.Clear();
            _adamStep = 0;

            for (int l = 0; l < layerSizes.Length - 1; l++)
            {
                bool isOutput = (l == layerSizes.Length - 2);
                _denseLayers.Add(CreateDenseLayer(layerSizes[l], layerSizes[l + 1], isOutput));
            }
        }

        private ConvLayerState CreateConvLayer(int inC, int outC)
        {
            int wLen = outC * inC * 9;
            double stdDev = Math.Sqrt(2.0 / (inC * 9));
            var state = new ConvLayerState
            {
                InChannels = inC,
                OutChannels = outC,
                Weights = new double[wLen],
                Biases = new double[outC],
                MWeights = new double[wLen],
                VWeights = new double[wLen],
                MBiases = new double[outC],
                VBiases = new double[outC]
            };

            for (int i = 0; i < wLen; i++)
            {
                state.Weights[i] = SampleGaussian() * stdDev;
            }
            return state;
        }

        private DenseLayerState CreateDenseLayer(int fanIn, int fanOut, bool isOutput)
        {
            double stdDev = isOutput ? Math.Sqrt(1.0 / fanIn) : Math.Sqrt(2.0 / fanIn);
            var state = new DenseLayerState
            {
                FanIn = fanIn,
                FanOut = fanOut,
                Weights = new double[fanIn, fanOut],
                Biases = new double[fanOut],
                MWeights = new double[fanIn, fanOut],
                VWeights = new double[fanIn, fanOut],
                MBiases = new double[fanOut],
                VBiases = new double[fanOut]
            };

            for (int i = 0; i < fanIn; i++)
            {
                for (int j = 0; j < fanOut; j++)
                {
                    state.Weights[i, j] = SampleGaussian() * stdDev;
                }
            }
            return state;
        }

        private double SampleGaussian()
        {
            double u1 = 1.0 - _rng.NextDouble();
            double u2 = 1.0 - _rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }

        public int GetLabelIndex(string label)
        {
            for (int i = 0; i < Labels.Length; i++)
            {
                if (string.Equals(Labels[i], label, StringComparison.Ordinal))
                    return i;
            }
            return -1;
        }

        public double[] GetLastFeatureMap28x28() => (double[])_lastFeatureMap.Clone();

        public NetworkVisualizationSnapshot GetVisualizationSnapshot()
        {
            return new NetworkVisualizationSnapshot
            {
                ModelType = ModelType,
                Labels = (string[])Labels.Clone(),
                Input28x28 = (double[])_lastInput.Clone(),
                Conv1FeatureMaps = _lastConv1Maps.Select(m => (double[])m.Clone()).ToList(),
                DenseActivations = _lastDenseActivations.Select(a => (double[])a.Clone()).ToArray(),
                LastDenseWeights = _denseLayers.Count >= 1 ? _denseLayers[^1].Weights : null,
                PrevDenseWeights = _denseLayers.Count >= 2 ? _denseLayers[^2].Weights : null
            };
        }

        public double[] Predict(double[] inputs)
        {
            if (inputs == null || inputs.Length != InputSize)
                throw new ArgumentException($"Vstup musí mít délku {InputSize}.", nameof(inputs));

            return ModelType == "cnn"
                ? ForwardCnn(inputs, out _, out _, out _, out _, out _)
                : ForwardMlp(inputs, out _);
        }

        private double[] ForwardMlp(double[] inputs, out double[][] activations)
        {
            int count = _denseLayers.Count;
            activations = new double[count + 1][];
            activations[0] = inputs;

            for (int l = 0; l < count; l++)
            {
                var layer = _denseLayers[l];
                bool isOutput = (l == count - 1);
                double[] prev = activations[l];
                double[] next = new double[layer.FanOut];

                for (int j = 0; j < layer.FanOut; j++)
                {
                    double sum = layer.Biases[j];
                    for (int i = 0; i < layer.FanIn; i++)
                    {
                        sum += prev[i] * layer.Weights[i, j];
                    }
                    next[j] = isOutput ? sum : Math.Max(0.0, sum);
                }

                if (isOutput) next = Softmax(next);
                activations[l + 1] = next;
            }

            // For MLP, visualize input weighted by absolute first-layer sensitivity
            Array.Copy(inputs, _lastInput, 784);
            Array.Copy(inputs, _lastFeatureMap, 784);
            _lastConv1Maps.Clear();
            _lastDenseActivations = activations.Select(a => (double[])a.Clone()).ToArray();
            return activations[^1];
        }

        private double[] ForwardCnn(
            double[] inputs,
            out List<double[]> convOutputs,
            out List<int[]> poolMaxIndices,
            out List<(int H, int W)> convDims,
            out double[] flattened,
            out double[][] denseActivations)
        {
            convOutputs = new List<double[]>(_convLayers.Count);
            poolMaxIndices = new List<int[]>(_convLayers.Count);
            convDims = new List<(int H, int W)>(_convLayers.Count);

            double[] current = inputs;
            int h = 28, w = 28;

            for (int c = 0; c < _convLayers.Count; c++)
            {
                convDims.Add((h, w));
                var conv = _convLayers[c];
                double[] convOut = Conv2DForward(current, conv, h, w);
                convOutputs.Add(convOut);

                if (c == 0)
                {
                    UpdateConv1FeatureMap(convOut, conv.OutChannels, h, w);
                }

                (double[] pooled, int[] maxIdx, int nextH, int nextW) = MaxPool2x2Forward(convOut, conv.OutChannels, h, w);
                poolMaxIndices.Add(maxIdx);
                current = pooled;
                h = nextH;
                w = nextW;
            }

            flattened = current;
            int denseCount = _denseLayers.Count;
            denseActivations = new double[denseCount + 1][];
            denseActivations[0] = flattened;

            for (int l = 0; l < denseCount; l++)
            {
                var layer = _denseLayers[l];
                bool isOutput = (l == denseCount - 1);
                double[] prev = denseActivations[l];
                double[] next = new double[layer.FanOut];

                for (int j = 0; j < layer.FanOut; j++)
                {
                    double sum = layer.Biases[j];
                    for (int i = 0; i < layer.FanIn; i++)
                    {
                        sum += prev[i] * layer.Weights[i, j];
                    }
                    next[j] = isOutput ? sum : Math.Max(0.0, sum);
                }

                if (isOutput) next = Softmax(next);
                denseActivations[l + 1] = next;
            }

            Array.Copy(inputs, _lastInput, 784);
            _lastDenseActivations = denseActivations.Select(a => (double[])a.Clone()).ToArray();
            return denseActivations[^1];
        }

        private void UpdateConv1FeatureMap(double[] convOut, int channels, int h, int w)
        {
            double maxVal = 1e-6;
            int hw = h * w;
            double[] map = new double[hw];

            for (int idx = 0; idx < hw; idx++)
            {
                double sum = 0.0;
                for (int c = 0; c < channels; c++)
                {
                    sum += convOut[c * hw + idx];
                }
                double avg = sum / channels;
                map[idx] = avg;
                if (avg > maxVal) maxVal = avg;
            }

            _lastConv1Maps.Clear();
            for (int c = 0; c < channels; c++)
            {
                double chMax = 1e-6;
                for (int idx = 0; idx < hw; idx++)
                {
                    if (convOut[c * hw + idx] > chMax) chMax = convOut[c * hw + idx];
                }
                double[] chMap = new double[hw];
                for (int idx = 0; idx < hw; idx++)
                {
                    chMap[idx] = Math.Clamp(convOut[c * hw + idx] / chMax, 0.0, 1.0);
                }
                _lastConv1Maps.Add(chMap);
            }

            for (int idx = 0; idx < hw; idx++)
            {
                _lastFeatureMap[idx] = Math.Clamp(map[idx] / maxVal, 0.0, 1.0);
            }
        }

        private static double[] Conv2DForward(double[] input, ConvLayerState layer, int h, int w)
        {
            int inC = layer.InChannels;
            int outC = layer.OutChannels;
            int hw = h * w;
            double[] output = new double[outC * hw];

            for (int oc = 0; oc < outC; oc++)
            {
                double bias = layer.Biases[oc];
                int outChannelOffset = oc * hw;

                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        double sum = bias;
                        for (int ic = 0; ic < inC; ic++)
                        {
                            int inChannelOffset = ic * hw;
                            int wBase = (oc * inC + ic) * 9;

                            for (int ky = 0; ky < 3; ky++)
                            {
                                int iy = y + ky - 1;
                                if (iy < 0 || iy >= h) continue;

                                int inRowOffset = inChannelOffset + iy * w;
                                int wRowOffset = wBase + ky * 3;

                                for (int kx = 0; kx < 3; kx++)
                                {
                                    int ix = x + kx - 1;
                                    if (ix < 0 || ix >= w) continue;

                                    sum += input[inRowOffset + ix] * layer.Weights[wRowOffset + kx];
                                }
                            }
                        }
                        output[outChannelOffset + y * w + x] = Math.Max(0.0, sum);
                    }
                }
            }

            return output;
        }

        private static (double[] Output, int[] MaxIndices, int OutH, int OutW) MaxPool2x2Forward(double[] input, int channels, int h, int w)
        {
            int outH = h / 2;
            int outW = w / 2;
            int inHw = h * w;
            int outHw = outH * outW;

            double[] output = new double[channels * outHw];
            int[] maxIndices = new int[channels * outHw];

            for (int c = 0; c < channels; c++)
            {
                int inBase = c * inHw;
                int outBase = c * outHw;

                for (int oy = 0; oy < outH; oy++)
                {
                    int iy0 = oy * 2;
                    for (int ox = 0; ox < outW; ox++)
                    {
                        int ix0 = ox * 2;
                        double bestVal = double.NegativeInfinity;
                        int bestIdx = inBase + iy0 * w + ix0;

                        for (int dy = 0; dy < 2; dy++)
                        {
                            for (int dx = 0; dx < 2; dx++)
                            {
                                int idx = inBase + (iy0 + dy) * w + (ix0 + dx);
                                if (input[idx] > bestVal)
                                {
                                    bestVal = input[idx];
                                    bestIdx = idx;
                                }
                            }
                        }

                        int outIdx = outBase + oy * outW + ox;
                        output[outIdx] = bestVal;
                        maxIndices[outIdx] = bestIdx;
                    }
                }
            }

            return (output, maxIndices, outH, outW);
        }

        private static double[] Softmax(double[] logits)
        {
            double maxLogit = double.NegativeInfinity;
            for (int i = 0; i < logits.Length; i++)
            {
                if (logits[i] > maxLogit) maxLogit = logits[i];
            }

            double[] probabilities = new double[logits.Length];
            double sumExp = 0.0;
            for (int i = 0; i < logits.Length; i++)
            {
                double val = Math.Exp(logits[i] - maxLogit);
                probabilities[i] = val;
                sumExp += val;
            }

            if (sumExp <= 0.0 || double.IsNaN(sumExp) || double.IsInfinity(sumExp))
            {
                Array.Fill(probabilities, 1.0 / logits.Length);
                return probabilities;
            }

            for (int i = 0; i < logits.Length; i++)
            {
                probabilities[i] /= sumExp;
            }

            return probabilities;
        }

        public void TrainWithReplay(double[] inputs, int correctLabelIndex, double learningRate = 0.001, int steps = 3)
        {
            if (correctLabelIndex < 0 || correctLabelIndex >= OutputSize) return;

            double[] copy = (double[])inputs.Clone();
            AddToReplayBuffer(copy, correctLabelIndex);

            for (int s = 0; s < steps; s++)
            {
                TrainStep(copy, correctLabelIndex, learningRate);

                int replayCount = Math.Min(3, _replayBuffer.Count);
                for (int r = 0; r < replayCount; r++)
                {
                    var sample = _replayBuffer[_rng.Next(_replayBuffer.Count)];
                    TrainStep(sample.Input, sample.LabelIndex, learningRate * 0.5);
                }
            }
        }

        public void AddToReplayBuffer(double[] inputs, int labelIndex)
        {
            if (labelIndex < 0 || labelIndex >= OutputSize || inputs.Length != InputSize) return;
            _replayBuffer.Add(((double[])inputs.Clone(), labelIndex));
            if (_replayBuffer.Count > MaxReplayBufferSize)
            {
                _replayBuffer.RemoveAt(0);
            }
        }

        public int ReplayBufferCount => _replayBuffer.Count;

        public void RetrainOnBuffer(int epochs = 3, double learningRate = 0.001)
        {
            if (_replayBuffer.Count == 0) return;

            var indices = Enumerable.Range(0, _replayBuffer.Count).ToArray();
            for (int e = 0; e < epochs; e++)
            {
                for (int i = indices.Length - 1; i > 0; i--)
                {
                    int j = _rng.Next(i + 1);
                    (indices[i], indices[j]) = (indices[j], indices[i]);
                }

                foreach (int idx in indices)
                {
                    var sample = _replayBuffer[idx];
                    TrainStep(sample.Input, sample.LabelIndex, learningRate);
                }
            }
        }

        private void TrainStep(double[] inputs, int correctLabelIndex, double learningRate)
        {
            if (ModelType == "cnn")
            {
                TrainStepCnn(inputs, correctLabelIndex, learningRate);
            }
            else
            {
                TrainStepMlp(inputs, correctLabelIndex, learningRate);
            }
        }

        private void TrainStepMlp(double[] inputs, int correctLabelIndex, double learningRate)
        {
            double[] probs = ForwardMlp(inputs, out double[][] activations);
            int count = _denseLayers.Count;
            double[][] deltas = new double[count][];

            double[] outDelta = new double[OutputSize];
            for (int i = 0; i < OutputSize; i++)
            {
                outDelta[i] = probs[i] - (i == correctLabelIndex ? 1.0 : 0.0);
            }
            deltas[count - 1] = outDelta;

            for (int l = count - 2; l >= 0; l--)
            {
                deltas[l] = BackpropDenseDelta(deltas[l + 1], _denseLayers[l + 1], activations[l + 1], applyReluMask: true);
            }

            _adamStep++;
            for (int l = 0; l < count; l++)
            {
                ApplyAdamDense(_denseLayers[l], activations[l], deltas[l], learningRate);
            }
        }

        private void TrainStepCnn(double[] inputs, int correctLabelIndex, double learningRate)
        {
            double[] probs = ForwardCnn(
                inputs,
                out var convOutputs,
                out var poolMaxIndices,
                out var convDims,
                out _,
                out double[][] denseActivations);

            int denseCount = _denseLayers.Count;
            double[][] denseDeltas = new double[denseCount][];

            double[] outDelta = new double[OutputSize];
            for (int i = 0; i < OutputSize; i++)
            {
                outDelta[i] = probs[i] - (i == correctLabelIndex ? 1.0 : 0.0);
            }
            denseDeltas[denseCount - 1] = outDelta;

            for (int l = denseCount - 2; l >= 0; l--)
            {
                denseDeltas[l] = BackpropDenseDelta(denseDeltas[l + 1], _denseLayers[l + 1], denseActivations[l + 1], applyReluMask: true);
            }

            // Gradient flowing back into flattened pooled output
            double[] dGrad = BackpropDenseDelta(denseDeltas[0], _denseLayers[0], denseActivations[0], applyReluMask: false);

            var convWeightGrads = new double[_convLayers.Count][];
            var convBiasGrads = new double[_convLayers.Count][];

            for (int c = _convLayers.Count - 1; c >= 0; c--)
            {
                var conv = _convLayers[c];
                var (h, w) = convDims[c];
                double[] convOut = convOutputs[c];
                int[] maxIdx = poolMaxIndices[c];

                // Unpool
                double[] dConvOut = new double[convOut.Length];
                for (int i = 0; i < maxIdx.Length; i++)
                {
                    dConvOut[maxIdx[i]] += dGrad[i];
                }

                // ReLU derivative
                for (int i = 0; i < dConvOut.Length; i++)
                {
                    if (convOut[i] <= 0.0) dConvOut[i] = 0.0;
                }

                // Input to this conv layer
                double[] convIn = c == 0 ? inputs : PoolOutputFromPrev(convOutputs[c - 1], poolMaxIndices[c - 1]);
                (double[] dIn, double[] dW, double[] dB) = Conv2DBackward(convIn, dConvOut, conv, h, w);

                convWeightGrads[c] = dW;
                convBiasGrads[c] = dB;
                dGrad = dIn;
            }

            _adamStep++;
            for (int l = 0; l < denseCount; l++)
            {
                ApplyAdamDense(_denseLayers[l], denseActivations[l], denseDeltas[l], learningRate);
            }
            for (int c = 0; c < _convLayers.Count; c++)
            {
                ApplyAdamConv(_convLayers[c], convWeightGrads[c], convBiasGrads[c], learningRate);
            }
        }

        private static double[] PoolOutputFromPrev(double[] prevConvOut, int[] maxIndices)
        {
            double[] pooled = new double[maxIndices.Length];
            for (int i = 0; i < maxIndices.Length; i++)
            {
                pooled[i] = prevConvOut[maxIndices[i]];
            }
            return pooled;
        }

        private static double[] BackpropDenseDelta(double[] nextDelta, DenseLayerState nextLayer, double[] currentAct, bool applyReluMask)
        {
            double[] delta = new double[nextLayer.FanIn];
            for (int i = 0; i < nextLayer.FanIn; i++)
            {
                if (applyReluMask && currentAct[i] <= 0.0)
                {
                    delta[i] = 0.0;
                    continue;
                }

                double error = 0.0;
                for (int j = 0; j < nextLayer.FanOut; j++)
                {
                    error += nextDelta[j] * nextLayer.Weights[i, j];
                }
                delta[i] = error;
            }
            return delta;
        }

        private static (double[] dInput, double[] dWeights, double[] dBiases) Conv2DBackward(
            double[] input, double[] dOut, ConvLayerState layer, int h, int w)
        {
            int inC = layer.InChannels;
            int outC = layer.OutChannels;
            int hw = h * w;

            double[] dInput = new double[inC * hw];
            double[] dWeights = new double[layer.Weights.Length];
            double[] dBiases = new double[outC];

            for (int oc = 0; oc < outC; oc++)
            {
                int outOffset = oc * hw;
                double bGrad = 0.0;

                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        double grad = dOut[outOffset + y * w + x];
                        if (grad == 0.0) continue;
                        bGrad += grad;

                        for (int ic = 0; ic < inC; ic++)
                        {
                            int inOffset = ic * hw;
                            int wBase = (oc * inC + ic) * 9;

                            for (int ky = 0; ky < 3; ky++)
                            {
                                int iy = y + ky - 1;
                                if (iy < 0 || iy >= h) continue;

                                int inRow = inOffset + iy * w;
                                int wRow = wBase + ky * 3;

                                for (int kx = 0; kx < 3; kx++)
                                {
                                    int ix = x + kx - 1;
                                    if (ix < 0 || ix >= w) continue;

                                    int inIdx = inRow + ix;
                                    int wIdx = wRow + kx;
                                    dWeights[wIdx] += grad * input[inIdx];
                                    dInput[inIdx] += grad * layer.Weights[wIdx];
                                }
                            }
                        }
                    }
                }

                dBiases[oc] = bGrad;
            }

            return (dInput, dWeights, dBiases);
        }

        private void ApplyAdamDense(DenseLayerState layer, double[] prevAct, double[] delta, double learningRate)
        {
            const double beta1 = 0.9;
            const double beta2 = 0.999;
            const double eps = 1e-8;
            double beta1Corr = 1.0 - Math.Pow(beta1, _adamStep);
            double beta2Corr = 1.0 - Math.Pow(beta2, _adamStep);

            for (int j = 0; j < layer.FanOut; j++)
            {
                double gB = delta[j];
                layer.MBiases[j] = beta1 * layer.MBiases[j] + (1.0 - beta1) * gB;
                layer.VBiases[j] = beta2 * layer.VBiases[j] + (1.0 - beta2) * gB * gB;
                layer.Biases[j] -= learningRate * (layer.MBiases[j] / beta1Corr) / (Math.Sqrt(layer.VBiases[j] / beta2Corr) + eps);

                for (int i = 0; i < layer.FanIn; i++)
                {
                    double gW = gB * prevAct[i];
                    layer.MWeights[i, j] = beta1 * layer.MWeights[i, j] + (1.0 - beta1) * gW;
                    layer.VWeights[i, j] = beta2 * layer.VWeights[i, j] + (1.0 - beta2) * gW * gW;
                    layer.Weights[i, j] -= learningRate * (layer.MWeights[i, j] / beta1Corr) / (Math.Sqrt(layer.VWeights[i, j] / beta2Corr) + eps);
                }
            }
        }

        private void ApplyAdamConv(ConvLayerState layer, double[] dW, double[] dB, double learningRate)
        {
            const double beta1 = 0.9;
            const double beta2 = 0.999;
            const double eps = 1e-8;
            double beta1Corr = 1.0 - Math.Pow(beta1, _adamStep);
            double beta2Corr = 1.0 - Math.Pow(beta2, _adamStep);

            for (int i = 0; i < layer.Biases.Length; i++)
            {
                layer.MBiases[i] = beta1 * layer.MBiases[i] + (1.0 - beta1) * dB[i];
                layer.VBiases[i] = beta2 * layer.VBiases[i] + (1.0 - beta2) * dB[i] * dB[i];
                layer.Biases[i] -= learningRate * (layer.MBiases[i] / beta1Corr) / (Math.Sqrt(layer.VBiases[i] / beta2Corr) + eps);
            }

            for (int i = 0; i < layer.Weights.Length; i++)
            {
                layer.MWeights[i] = beta1 * layer.MWeights[i] + (1.0 - beta1) * dW[i];
                layer.VWeights[i] = beta2 * layer.VWeights[i] + (1.0 - beta2) * dW[i] * dW[i];
                layer.Weights[i] -= learningRate * (layer.MWeights[i] / beta1Corr) / (Math.Sqrt(layer.VWeights[i] / beta2Corr) + eps);
            }
        }

        public void SaveWeights(string filePath)
        {
            double[][] flatWeights = new double[_denseLayers.Count][];
            double[][] biasesCopy = new double[_denseLayers.Count][];

            for (int l = 0; l < _denseLayers.Count; l++)
            {
                var layer = _denseLayers[l];
                double[] flat = new double[layer.FanIn * layer.FanOut];
                for (int i = 0; i < layer.FanIn; i++)
                {
                    for (int j = 0; j < layer.FanOut; j++)
                    {
                        flat[i * layer.FanOut + j] = layer.Weights[i, j];
                    }
                }
                flatWeights[l] = flat;
                biasesCopy[l] = (double[])layer.Biases.Clone();
            }

            int[] denseSizes = new[] { _denseLayers[0].FanIn }.Concat(_denseLayers.Select(d => d.FanOut)).ToArray();

            var dto = new WeightsDto
            {
                ModelType = ModelType,
                LayerSizes = denseSizes,
                Labels = (string[])Labels.Clone(),
                ConvLayers = ModelType == "cnn"
                    ? _convLayers.Select(c => new ConvLayerDto
                    {
                        InChannels = c.InChannels,
                        OutChannels = c.OutChannels,
                        KernelSize = c.KernelSize,
                        Padding = c.Padding,
                        Weights = (double[])c.Weights.Clone(),
                        Biases = (double[])c.Biases.Clone()
                    }).ToArray()
                    : null,
                Weights = flatWeights,
                Biases = biasesCopy
            };

            File.WriteAllText(filePath, JsonSerializer.Serialize(dto));
        }

        public bool LoadWeights(string filePath)
        {
            if (!File.Exists(filePath)) return false;

            try
            {
                var dto = JsonSerializer.Deserialize<WeightsDto>(File.ReadAllText(filePath));
                if (dto == null) return false;

                if (string.Equals(dto.ModelType, "cnn", StringComparison.OrdinalIgnoreCase) &&
                    dto.ConvLayers != null && dto.LayerSizes != null && dto.Weights != null && dto.Biases != null)
                {
                    return LoadCnnFormat(dto);
                }

                if (dto.LayerSizes != null && dto.Weights != null && dto.Biases != null)
                {
                    return LoadMlpFormat(dto);
                }

                if (dto.Weights1 != null && dto.Biases1 != null && dto.Weights2 != null && dto.Biases2 != null)
                {
                    return LoadLegacyFormat(dto);
                }

                return false;
            }
            catch
            {
                return false;
            }
        }

        private bool LoadCnnFormat(WeightsDto dto)
        {
            if (dto.ConvLayers == null || dto.ConvLayers.Length == 0 ||
                dto.LayerSizes == null || dto.LayerSizes.Length < 2 ||
                dto.Weights == null || dto.Biases == null ||
                dto.Weights.Length != dto.LayerSizes.Length - 1 ||
                dto.Biases.Length != dto.LayerSizes.Length - 1)
            {
                return false;
            }

            int outputSize = dto.LayerSizes[^1];
            string[] labels = (dto.Labels != null && dto.Labels.Length == outputSize)
                ? (string[])dto.Labels.Clone()
                : Enumerable.Range(0, outputSize).Select(i => i.ToString()).ToArray();

            foreach (var c in dto.ConvLayers)
            {
                if (c.InChannels <= 0 || c.OutChannels <= 0 || c.KernelSize != 3 ||
                    c.Weights.Length != c.OutChannels * c.InChannels * 9 ||
                    c.Biases.Length != c.OutChannels)
                {
                    return false;
                }
            }

            for (int l = 0; l < dto.LayerSizes.Length - 1; l++)
            {
                int fanIn = dto.LayerSizes[l];
                int fanOut = dto.LayerSizes[l + 1];
                if (fanIn <= 0 || fanOut <= 0 ||
                    dto.Weights[l].Length != fanIn * fanOut ||
                    dto.Biases[l].Length != fanOut)
                {
                    return false;
                }
            }

            ModelType = "cnn";
            Labels = labels;
            _convLayers.Clear();
            _denseLayers.Clear();
            _adamStep = 0;

            foreach (var c in dto.ConvLayers)
            {
                var state = CreateConvLayer(c.InChannels, c.OutChannels);
                Array.Copy(c.Weights, state.Weights, c.Weights.Length);
                Array.Copy(c.Biases, state.Biases, c.Biases.Length);
                _convLayers.Add(state);
            }

            for (int l = 0; l < dto.LayerSizes.Length - 1; l++)
            {
                int fanIn = dto.LayerSizes[l];
                int fanOut = dto.LayerSizes[l + 1];
                bool isOutput = (l == dto.LayerSizes.Length - 2);
                var state = CreateDenseLayer(fanIn, fanOut, isOutput);
                double[] flat = dto.Weights[l];
                for (int i = 0; i < fanIn; i++)
                {
                    for (int j = 0; j < fanOut; j++)
                    {
                        state.Weights[i, j] = flat[i * fanOut + j];
                    }
                }
                Array.Copy(dto.Biases[l], state.Biases, fanOut);
                _denseLayers.Add(state);
            }

            return true;
        }

        private bool LoadMlpFormat(WeightsDto dto)
        {
            int layerCount = dto.LayerSizes!.Length - 1;
            if (layerCount < 1 || dto.Weights!.Length != layerCount || dto.Biases!.Length != layerCount)
                return false;

            int outputSize = dto.LayerSizes[^1];
            string[] labels = (dto.Labels != null && dto.Labels.Length == outputSize)
                ? (string[])dto.Labels.Clone()
                : Enumerable.Range(0, outputSize).Select(i => i.ToString()).ToArray();

            for (int l = 0; l < layerCount; l++)
            {
                int fanIn = dto.LayerSizes[l];
                int fanOut = dto.LayerSizes[l + 1];
                if (fanIn <= 0 || fanOut <= 0 ||
                    dto.Weights[l].Length != fanIn * fanOut ||
                    dto.Biases[l].Length != fanOut)
                {
                    return false;
                }
            }

            Labels = labels;
            InitializeMlp(dto.LayerSizes);

            for (int l = 0; l < layerCount; l++)
            {
                var layer = _denseLayers[l];
                double[] flat = dto.Weights[l];
                for (int i = 0; i < layer.FanIn; i++)
                {
                    for (int j = 0; j < layer.FanOut; j++)
                    {
                        layer.Weights[i, j] = flat[i * layer.FanOut + j];
                    }
                }
                Array.Copy(dto.Biases[l], layer.Biases, layer.FanOut);
            }

            return true;
        }

        private bool LoadLegacyFormat(WeightsDto dto)
        {
            const int legacyIn = 784;
            const int legacyHidden = 128;
            const int legacyOut = 10;

            if (dto.Weights1!.Length != legacyIn * legacyHidden ||
                dto.Biases1!.Length != legacyHidden ||
                dto.Weights2!.Length != legacyHidden * legacyOut ||
                dto.Biases2!.Length != legacyOut)
            {
                return false;
            }

            Labels = Enumerable.Range(0, 10).Select(i => i.ToString()).ToArray();
            InitializeMlp(new[] { legacyIn, legacyHidden, legacyOut });

            for (int i = 0; i < legacyIn; i++)
            {
                for (int j = 0; j < legacyHidden; j++)
                {
                    _denseLayers[0].Weights[i, j] = dto.Weights1[i * legacyHidden + j];
                }
            }
            Array.Copy(dto.Biases1, _denseLayers[0].Biases, legacyHidden);

            for (int i = 0; i < legacyHidden; i++)
            {
                for (int j = 0; j < legacyOut; j++)
                {
                    _denseLayers[1].Weights[i, j] = dto.Weights2[i * legacyOut + j];
                }
            }
            Array.Copy(dto.Biases2, _denseLayers[1].Biases, legacyOut);

            return true;
        }
    }
}
