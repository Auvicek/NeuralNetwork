using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;

namespace neural_engine
{
    public partial class NetworkMapWindow : Window
    {
        private NetworkVisualizationSnapshot? _lastSnapshot;

        public NetworkMapWindow()
        {
            InitializeComponent();
        }

        public void UpdateVisualization(NetworkVisualizationSnapshot snapshot)
        {
            _lastSnapshot = snapshot;
            RenderConvMaps(snapshot);
            RenderGraph(snapshot);
        }

        private void NetworkGraphCanvas_SizeChanged(object sender, SizeChangedEventArgs e)
        {
            if (_lastSnapshot != null)
            {
                RenderGraph(_lastSnapshot);
            }
        }

        private void RenderConvMaps(NetworkVisualizationSnapshot snapshot)
        {
            ConvMapsPanel.Children.Clear();

            if (snapshot.Input28x28.Length == 784)
            {
                ConvMapsPanel.Children.Add(CreateMapTile("Vstup", snapshot.Input28x28, grayscale: true));
            }

            for (int c = 0; c < snapshot.Conv1FeatureMaps.Count; c++)
            {
                ConvMapsPanel.Children.Add(CreateMapTile($"F{c + 1}", snapshot.Conv1FeatureMaps[c], grayscale: false));
            }
        }

        private static UIElement CreateMapTile(string title, double[] map28, bool grayscale)
        {
            var bmp = new WriteableBitmap(28, 28, 96, 96, PixelFormats.Bgr32, null);
            byte[] buf = new byte[784 * 4];
            for (int i = 0; i < 784; i++)
            {
                double t = Math.Clamp(map28[i], 0.0, 1.0);
                byte r, g, b;
                if (grayscale)
                {
                    r = g = b = (byte)Math.Round(t * 255);
                }
                else
                {
                    r = (byte)Math.Round(t < 0.5 ? t * 2.0 * 20 : 20 + (t - 0.5) * 2.0 * 87);
                    g = (byte)Math.Round(t < 0.5 ? t * 2.0 * 150 : 150 + (t - 0.5) * 2.0 * 66);
                    b = (byte)Math.Round(t < 0.5 ? t * 2.0 * 140 : 140 + (t - 0.5) * 2.0 * 65);
                }
                int idx = i * 4;
                buf[idx] = b;
                buf[idx + 1] = g;
                buf[idx + 2] = r;
                buf[idx + 3] = 255;
            }
            bmp.WritePixels(new Int32Rect(0, 0, 28, 28), buf, 28 * 4, 0);

            var stack = new StackPanel { Margin = new Thickness(0, 0, 6, 6) };
            stack.Children.Add(new Border
            {
                BorderBrush = new SolidColorBrush(Color.FromRgb(50, 50, 54)),
                BorderThickness = new Thickness(1),
                Child = new Image
                {
                    Source = bmp,
                    Width = 42,
                    Height = 42
                }
            });
            stack.Children.Add(new TextBlock
            {
                Text = title,
                FontSize = 9,
                Foreground = new SolidColorBrush(Color.FromRgb(142, 142, 147)),
                HorizontalAlignment = HorizontalAlignment.Center,
                Margin = new Thickness(0, 2, 0, 0)
            });

            return stack;
        }

        private void RenderGraph(NetworkVisualizationSnapshot snapshot)
        {
            NetworkGraphCanvas.Children.Clear();
            double width = NetworkGraphCanvas.ActualWidth;
            double height = NetworkGraphCanvas.ActualHeight;
            if (width < 100 || height < 100 || snapshot.DenseActivations.Length < 2) return;

            // Show up to 3 dense columns: [Flatten/In] -> [Hidden] -> [Output]
            double[] layer0 = snapshot.DenseActivations[0];
            double[] layerHidden = snapshot.DenseActivations.Length >= 3
                ? snapshot.DenseActivations[^2]
                : snapshot.DenseActivations[0];
            double[] layerOut = snapshot.DenseActivations[^1];

            var topIn = GetTopIndices(layer0, 14);
            var topHidden = GetTopIndices(layerHidden, 20);
            var topOut = Enumerable.Range(0, layerOut.Length)
                .OrderByDescending(i => layerOut[i])
                .Take(Math.Min(12, layerOut.Length))
                .ToList();

            double xIn = width * 0.14;
            double xHidden = width * 0.50;
            double xOut = width * 0.84;

            var posIn = ComputeNodePositions(topIn.Count, xIn, height);
            var posHidden = ComputeNodePositions(topHidden.Count, xHidden, height);
            var posOut = ComputeNodePositions(topOut.Count, xOut, height);

            // Draw edges: Input/Flatten -> Hidden
            if (snapshot.PrevDenseWeights != null && snapshot.DenseActivations.Length >= 3)
            {
                DrawSynapses(topIn, posIn, layer0, topHidden, posHidden, snapshot.PrevDenseWeights);
            }

            // Draw edges: Hidden -> Output
            if (snapshot.LastDenseWeights != null)
            {
                DrawSynapses(topHidden, posHidden, layerHidden, topOut, posOut, snapshot.LastDenseWeights);
            }

            // Draw column titles
            DrawColumnHeader("Příznaky (Top 14)", xIn);
            DrawColumnHeader("Skrytá vrstva (Top 20)", xHidden);
            DrawColumnHeader("Výstup (Top 12)", xOut);

            // Draw nodes
            double maxIn = Math.Max(1e-6, topIn.Max(idx => layer0[idx]));
            for (int i = 0; i < topIn.Count; i++)
            {
                int idx = topIn[i];
                double norm = layer0[idx] / maxIn;
                DrawNode(posIn[i], 7, norm, $"#{idx}", $"{layer0[idx]:F2}", leftSide: true);
            }

            double maxHid = Math.Max(1e-6, topHidden.Max(idx => layerHidden[idx]));
            for (int i = 0; i < topHidden.Count; i++)
            {
                int idx = topHidden[i];
                double norm = layerHidden[idx] / maxHid;
                DrawNode(posHidden[i], 8, norm, null, $"H{idx}: {layerHidden[idx]:F2}", leftSide: false);
            }

            for (int i = 0; i < topOut.Count; i++)
            {
                int idx = topOut[i];
                double prob = layerOut[idx];
                string label = idx < snapshot.Labels.Length ? snapshot.Labels[idx] : idx.ToString();
                DrawNode(posOut[i], 10, prob, $"{label} ({prob * 100:F1}%)", $"{label}: {prob * 100:F1} %", leftSide: false, isOutput: true);
            }
        }

        private static List<int> GetTopIndices(double[] values, int count)
        {
            return Enumerable.Range(0, values.Length)
                .OrderByDescending(i => values[i])
                .Take(Math.Min(count, values.Length))
                .OrderBy(i => i)
                .ToList();
        }

        private static List<Point> ComputeNodePositions(int count, double x, double height)
        {
            var pts = new List<Point>(count);
            double topPad = 36;
            double usable = Math.Max(40, height - topPad - 20);
            for (int i = 0; i < count; i++)
            {
                double y = count == 1 ? topPad + usable / 2.0 : topPad + (usable * i / (count - 1));
                pts.Add(new Point(x, y));
            }
            return pts;
        }

        private void DrawSynapses(
            List<int> srcIndices, List<Point> srcPos, double[] srcActs,
            List<int> dstIndices, List<Point> dstPos, double[,] weights)
        {
            int rows = weights.GetLength(0);
            int cols = weights.GetLength(1);

            var signals = new List<(Point A, Point B, double Signal)>();
            double maxAbs = 1e-6;

            for (int i = 0; i < srcIndices.Count; i++)
            {
                int sIdx = srcIndices[i];
                if (sIdx >= rows) continue;
                double act = srcActs[sIdx];
                if (act <= 0.001) continue;

                for (int j = 0; j < dstIndices.Count; j++)
                {
                    int dIdx = dstIndices[j];
                    if (dIdx >= cols) continue;

                    double sig = act * weights[sIdx, dIdx];
                    double absSig = Math.Abs(sig);
                    if (absSig > maxAbs) maxAbs = absSig;
                    signals.Add((srcPos[i], dstPos[j], sig));
                }
            }

            foreach (var (a, b, sig) in signals)
            {
                double strength = Math.Clamp(Math.Abs(sig) / maxAbs, 0.0, 1.0);
                if (strength < 0.08) continue;

                byte alpha = (byte)(35 + strength * 190);
                Color color = sig >= 0
                    ? Color.FromArgb(alpha, 48, 209, 88)
                    : Color.FromArgb(alpha, 255, 69, 58);

                var line = new Line
                {
                    X1 = a.X,
                    Y1 = a.Y,
                    X2 = b.X,
                    Y2 = b.Y,
                    Stroke = new SolidColorBrush(color),
                    StrokeThickness = 0.6 + strength * 2.4
                };
                NetworkGraphCanvas.Children.Add(line);
            }
        }

        private void DrawColumnHeader(string text, double centerX)
        {
            var tb = new TextBlock
            {
                Text = text,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Foreground = new SolidColorBrush(Color.FromRgb(142, 142, 147))
            };
            Canvas.SetLeft(tb, centerX - 50);
            Canvas.SetTop(tb, 8);
            NetworkGraphCanvas.Children.Add(tb);
        }

        private void DrawNode(Point pos, double radius, double intensity, string? label, string tooltip, bool leftSide, bool isOutput = false)
        {
            double t = Math.Clamp(intensity, 0.0, 1.0);
            byte r = (byte)Math.Round(35 + t * (isOutput ? 72 : 0));
            byte g = (byte)Math.Round(35 + t * 185);
            byte b = (byte)Math.Round(40 + t * 165);

            var ellipse = new Ellipse
            {
                Width = radius * 2,
                Height = radius * 2,
                Fill = new SolidColorBrush(Color.FromRgb(r, g, b)),
                Stroke = new SolidColorBrush(t > 0.5 ? Color.FromRgb(107, 216, 205) : Color.FromRgb(90, 90, 96)),
                StrokeThickness = t > 0.5 ? 1.8 : 1.0,
                ToolTip = tooltip
            };

            Canvas.SetLeft(ellipse, pos.X - radius);
            Canvas.SetTop(ellipse, pos.Y - radius);
            NetworkGraphCanvas.Children.Add(ellipse);

            if (!string.IsNullOrEmpty(label))
            {
                var tb = new TextBlock
                {
                    Text = label,
                    FontSize = isOutput ? 12 : 10,
                    FontWeight = isOutput && t > 0.3 ? FontWeights.Bold : FontWeights.Normal,
                    Foreground = new SolidColorBrush(isOutput && t > 0.3 ? Colors.White : Color.FromRgb(174, 174, 178))
                };
                Canvas.SetLeft(tb, leftSide ? pos.X - 46 : pos.X + radius + 8);
                Canvas.SetTop(tb, pos.Y - 8);
                NetworkGraphCanvas.Children.Add(tb);
            }
        }
    }
}
