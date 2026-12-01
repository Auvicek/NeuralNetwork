using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace neural_engine
{
    public class PredictionItem : INotifyPropertyChanged
    {
        private string _label = "-";
        private double _probability;

        public string Label
        {
            get => _label;
            set
            {
                if (_label != value)
                {
                    _label = value;
                    OnPropertyChanged();
                }
            }
        }

        public double Probability
        {
            get => _probability;
            set
            {
                if (Math.Abs(_probability - value) > 0.001)
                {
                    _probability = value;
                    OnPropertyChanged();
                    OnPropertyChanged(nameof(PercentageText));
                }
            }
        }

        public string PercentageText => $"{Probability:F1} %";

        public event PropertyChangedEventHandler? PropertyChanged;

        private void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
            PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
    }

    public class HistoryItem
    {
        public string Expression { get; set; } = string.Empty;
        public string ResultText { get; set; } = string.Empty;
        public string Display => $"{Expression}  {ResultText}";
    }

    public partial class MainWindow : Window
    {
        private const int SingleCanvasSize = 56;
        private const int ModelInputSize = 28;
        private const int WideWidth = 140;
        private const int WideHeight = 42;
        private const int TopPredictionsCount = 5;
        private const string DefaultWeightsPath = "weights.json";
        private const string CustomSamplesPath = "custom_samples.json";

        private readonly double[,] _singlePixels = new double[SingleCanvasSize, SingleCanvasSize];
        private readonly double[,] _widePixels = new double[WideHeight, WideWidth];

        private readonly ObservableCollection<PredictionItem> _topPredictions = new();
        private readonly ObservableCollection<HistoryItem> _history = new();
        private readonly Dictionary<string, double> _variables = new(StringComparer.OrdinalIgnoreCase);
        private readonly List<CustomSample> _customSamples = new();

        private readonly NeuralNetwork _network = new();

        private WriteableBitmap? _singleBitmap;
        private WriteableBitmap? _wideBitmap;
        private WriteableBitmap? _previewBitmap;
        private WriteableBitmap? _featureMapBitmap;
        private NetworkMapWindow? _mapWindow;

        private bool _isMultiCharMode;
        private bool _isDrawing;
        private bool _isErasing;
        private bool _hasCanvasContent;
        private bool _hasUnsavedTraining;
        private Point? _lastMousePos;
        private string _currentPrediction = "-";

        public MainWindow()
        {
            InitializeComponent();
            InitializeBitmaps();
            InitializeLists();

            bool loaded = _network.LoadWeights(DefaultWeightsPath);
            LoadCustomSamples();

            UpdateModelInfo(loaded
                ? $"Načten model ({DefaultWeightsPath})"
                : "Inicializována nová CNN síť (bez natrénovaných vah)");
        }

        private void InitializeBitmaps()
        {
            _singleBitmap = new WriteableBitmap(SingleCanvasSize, SingleCanvasSize, 96, 96, PixelFormats.Bgr32, null);
            SingleCanvasImage.Source = _singleBitmap;

            _wideBitmap = new WriteableBitmap(WideWidth, WideHeight, 96, 96, PixelFormats.Bgr32, null);
            WideCanvasImage.Source = _wideBitmap;

            _previewBitmap = new WriteableBitmap(ModelInputSize, ModelInputSize, 96, 96, PixelFormats.Bgr32, null);
            PreprocessedPreviewImage.Source = _previewBitmap;

            _featureMapBitmap = new WriteableBitmap(ModelInputSize, ModelInputSize, 96, 96, PixelFormats.Bgr32, null);
            FeatureMapImage.Source = _featureMapBitmap;

            RefreshBitmapFromGrid(_singleBitmap, _singlePixels);
            RefreshBitmapFromGrid(_wideBitmap, _widePixels);
        }

        private void InitializeLists()
        {
            _topPredictions.Clear();
            for (int i = 0; i < TopPredictionsCount; i++)
            {
                _topPredictions.Add(new PredictionItem { Label = "-", Probability = 0 });
            }
            PredictionsList.ItemsSource = _topPredictions;
            HistoryListBox.ItemsSource = _history;
        }

        private void UpdateModelInfo(string status)
        {
            ModelInfoText.Text = $"ODHAD SÍTĚ ({_network.OutputSize} TŘÍD · {_network.ArchitectureSummary})";
            StatusText.Text = status;
        }

        private void CanvasMode_Changed(object sender, RoutedEventArgs e)
        {
            if (!IsLoaded) return;

            _isMultiCharMode = MultiModeRadio.IsChecked == true;
            SingleCanvasImage.Visibility = _isMultiCharMode ? Visibility.Collapsed : Visibility.Visible;
            WideCanvasImage.Visibility = _isMultiCharMode ? Visibility.Visible : Visibility.Collapsed;

            TrainingHintText.Visibility = _isMultiCharMode ? Visibility.Collapsed : Visibility.Visible;
            RecognitionLabelTitle.Text = _isMultiCharMode ? "Rozpoznaný výraz (OCR)" : "Rozpoznaný znak / objekt";

            ClearCanvas();
            this.Focus();
        }

        #region Mouse Drawing (Single 56x56 & Wide 140x42)

        private void PixelGrid_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) =>
            StartStroke(e.GetPosition(SingleCanvasImage), erase: false, wide: false);

        private void PixelGrid_MouseRightButtonDown(object sender, MouseButtonEventArgs e) =>
            StartStroke(e.GetPosition(SingleCanvasImage), erase: true, wide: false);

        private void PixelGrid_MouseMove(object sender, MouseEventArgs e)
        {
            if (!_isDrawing || _isMultiCharMode) return;
            ContinueStroke(e.GetPosition(SingleCanvasImage), wide: false);
        }

        private void WideCanvas_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) =>
            StartStroke(e.GetPosition(WideCanvasImage), erase: false, wide: true);

        private void WideCanvas_MouseRightButtonDown(object sender, MouseButtonEventArgs e) =>
            StartStroke(e.GetPosition(WideCanvasImage), erase: true, wide: true);

        private void WideCanvas_MouseMove(object sender, MouseEventArgs e)
        {
            if (!_isDrawing || !_isMultiCharMode) return;
            ContinueStroke(e.GetPosition(WideCanvasImage), wide: true);
        }

        private void PixelGrid_MouseUp(object sender, MouseButtonEventArgs e)
        {
            if (!_isDrawing) return;
            _isDrawing = false;
            _isErasing = false;
            _lastMousePos = null;

            if (_isMultiCharMode)
            {
                RunMultiCharInference();
            }
        }

        private void PixelGrid_MouseLeave(object sender, MouseEventArgs e)
        {
            if (_isDrawing && _isMultiCharMode)
            {
                RunMultiCharInference();
            }
            _isDrawing = false;
            _isErasing = false;
            _lastMousePos = null;
        }

        private void StartStroke(Point pos, bool erase, bool wide)
        {
            this.Focus();
            _isDrawing = true;
            _isErasing = erase;
            _lastMousePos = pos;
            DrawStrokeSegment(pos, pos, erase, wide);

            if (!wide) RunSingleInference();
        }

        private void ContinueStroke(Point pos, bool wide)
        {
            Point start = _lastMousePos ?? pos;
            DrawStrokeSegment(start, pos, _isErasing, wide);
            _lastMousePos = pos;

            if (!wide) RunSingleInference();
        }

        private void DrawStrokeSegment(Point from, Point to, bool erase, bool wide)
        {
            double actualW = wide ? WideCanvasImage.ActualWidth : SingleCanvasImage.ActualWidth;
            double actualH = wide ? WideCanvasImage.ActualHeight : SingleCanvasImage.ActualHeight;
            int gridW = wide ? WideWidth : SingleCanvasSize;
            int gridH = wide ? WideHeight : SingleCanvasSize;

            if (actualW <= 0 || actualH <= 0) return;

            double cellW = actualW / gridW;
            double cellH = actualH / gridH;
            double dx = to.X - from.X;
            double dy = to.Y - from.Y;
            double dist = Math.Sqrt(dx * dx + dy * dy);
            int steps = Math.Max(1, (int)Math.Ceiling(dist / (Math.Min(cellW, cellH) * 0.35)));

            for (int s = 0; s <= steps; s++)
            {
                double t = (double)s / steps;
                double gx = (from.X + dx * t) / cellW;
                double gy = (from.Y + dy * t) / cellH;
                PaintAt(gx, gy, erase, wide);
            }

            if (wide)
                RefreshBitmapFromGrid(_wideBitmap, _widePixels);
            else
                RefreshBitmapFromGrid(_singleBitmap, _singlePixels);
        }

        private void PaintAt(double gridX, double gridY, bool erase, bool wide)
        {
            int centerX = (int)Math.Floor(gridX);
            int centerY = (int)Math.Floor(gridY);
            int gridW = wide ? WideWidth : SingleCanvasSize;
            int gridH = wide ? WideHeight : SingleCanvasSize;
            int radius = wide ? 1 : 2;
            double[,] target = wide ? _widePixels : _singlePixels;

            for (int dy = -radius; dy <= radius; dy++)
            {
                for (int dx = -radius; dx <= radius; dx++)
                {
                    int x = centerX + dx;
                    int y = centerY + dy;
                    if (x < 0 || x >= gridW || y < 0 || y >= gridH) continue;

                    double distance = Math.Sqrt(dx * dx + dy * dy);
                    if (distance > radius + 0.35) continue;

                    double intensity = Math.Max(0.0, 1.0 - distance / (radius + 0.6));

                    if (erase)
                    {
                        target[y, x] = Math.Max(0.0, target[y, x] - intensity);
                    }
                    else
                    {
                        target[y, x] = Math.Min(1.0, target[y, x] + intensity);
                        _hasCanvasContent = true;
                    }
                }
            }
        }

        private static void RefreshBitmapFromGrid(WriteableBitmap? bitmap, double[,] grid)
        {
            if (bitmap == null) return;
            int height = grid.GetLength(0);
            int width = grid.GetLength(1);
            byte[] pixels = new byte[width * height * 4];

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    byte val = (byte)Math.Clamp((int)Math.Round(grid[y, x] * 255), 0, 255);
                    int idx = (y * width + x) * 4;
                    pixels[idx] = val;
                    pixels[idx + 1] = val;
                    pixels[idx + 2] = val;
                    pixels[idx + 3] = 255;
                }
            }

            bitmap.WritePixels(new Int32Rect(0, 0, width, height), pixels, width * 4, 0);
        }

        #endregion

        #region Inference, Image Upload & Neural Map

        private void RunSingleInference()
        {
            double[] input = ImagePreprocessor.NormalizeTo28x28(_singlePixels);
            if (input.All(v => v <= 0.0))
            {
                ResetPredictionDisplay();
                return;
            }

            double[] probabilities = _network.Predict(input);
            UpdateInspectorBitmaps(input, _network.GetLastFeatureMap28x28());
            UpdatePredictionsUi(probabilities);
            NotifyNetworkMapWindow();
        }

        private void RunMultiCharInference()
        {
            var segments = ImagePreprocessor.SegmentCharacters(_widePixels);
            if (segments.Count == 0)
            {
                ResetPredictionDisplay();
                return;
            }

            var sb = new StringBuilder();
            double sumConfidence = 0.0;
            double[]? lastProbs = null;
            double[]? lastInput = null;

            foreach (var seg in segments)
            {
                double[] probs = _network.Predict(seg.Pixels28x28);
                int bestIdx = 0;
                double bestProb = -1;
                for (int i = 0; i < probs.Length; i++)
                {
                    if (probs[i] > bestProb)
                    {
                        bestProb = probs[i];
                        bestIdx = i;
                    }
                }

                sb.Append(_network.Labels[bestIdx]);
                sumConfidence += bestProb * 100.0;
                lastProbs = probs;
                lastInput = seg.Pixels28x28;
            }

            if (lastInput != null && lastProbs != null)
            {
                UpdateInspectorBitmaps(lastInput, _network.GetLastFeatureMap28x28());
                UpdatePredictionsUi(lastProbs);
                NotifyNetworkMapWindow();
            }

            string recognized = sb.ToString();
            _currentPrediction = recognized;
            PredictedCharText.Text = recognized;
            ConfidenceText.Text = $"Prům. jistota ({segments.Count} zn.): {sumConfidence / segments.Count:F1} %";
            ExpressionBox.Text = recognized;
            ExpressionBox.CaretIndex = ExpressionBox.Text.Length;
        }

        private void NotifyNetworkMapWindow()
        {
            if (_mapWindow is { IsVisible: true })
            {
                _mapWindow.UpdateVisualization(_network.GetVisualizationSnapshot());
            }
        }

        private void OpenNetworkMap_Click(object sender, RoutedEventArgs e)
        {
            if (_mapWindow == null || !_mapWindow.IsVisible)
            {
                _mapWindow = new NetworkMapWindow { Owner = this };
                _mapWindow.Closed += (_, _) => _mapWindow = null;
                _mapWindow.Show();
            }
            else
            {
                _mapWindow.Activate();
            }

            _mapWindow.UpdateVisualization(_network.GetVisualizationSnapshot());
            this.Focus();
        }

        private void UploadImage_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter = "Obrázky (*.png;*.jpg;*.jpeg;*.bmp)|*.png;*.jpg;*.jpeg;*.bmp|Všechny soubory (*.*)|*.*",
                Title = "Vyber obrázek pro rozpoznání"
            };

            if (dialog.ShowDialog() == true)
            {
                try
                {
                    LoadImageIntoActiveCanvas(dialog.FileName);
                    StatusText.Text = $"Načten obrázek: {System.IO.Path.GetFileName(dialog.FileName)}";
                }
                catch (Exception ex)
                {
                    MessageBox.Show($"Obrázek se nepodařilo načíst: {ex.Message}", "Chyba obrázku", MessageBoxButton.OK, MessageBoxImage.Warning);
                }
            }

            this.Focus();
        }

        private void LoadImageIntoActiveCanvas(string filePath)
        {
            var bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.UriSource = new Uri(filePath, UriKind.Absolute);
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.EndInit();

            int targetW = _isMultiCharMode ? WideWidth : SingleCanvasSize;
            int targetH = _isMultiCharMode ? WideHeight : SingleCanvasSize;

            // Scale using DrawingVisual into exact canvas size, then convert to Gray8
            var visual = new DrawingVisual();
            using (var ctx = visual.RenderOpen())
            {
                ctx.DrawImage(bitmap, new Rect(0, 0, targetW, targetH));
            }
            var rtb = new RenderTargetBitmap(targetW, targetH, 96, 96, PixelFormats.Pbgra32);
            rtb.Render(visual);

            var gray = new FormatConvertedBitmap(rtb, PixelFormats.Gray8, null, 0);
            byte[] bytes = new byte[targetW * targetH];
            gray.CopyPixels(bytes, targetW, 0);

            // Auto-detect light background from corners and invert so strokes are bright on black
            double cornerAvg = (
                bytes[0] +
                bytes[targetW - 1] +
                bytes[(targetH - 1) * targetW] +
                bytes[targetH * targetW - 1]) / (4.0 * 255.0);
            bool invert = cornerAvg > 0.5;

            double[,] targetGrid = _isMultiCharMode ? _widePixels : _singlePixels;
            _hasCanvasContent = false;

            for (int y = 0; y < targetH; y++)
            {
                for (int x = 0; x < targetW; x++)
                {
                    double val = bytes[y * targetW + x] / 255.0;
                    if (invert) val = 1.0 - val;
                    val = val < 0.12 ? 0.0 : Math.Clamp(val, 0.0, 1.0);
                    targetGrid[y, x] = val;
                    if (val > 0.05) _hasCanvasContent = true;
                }
            }

            if (_isMultiCharMode)
            {
                RefreshBitmapFromGrid(_wideBitmap, _widePixels);
                RunMultiCharInference();
            }
            else
            {
                RefreshBitmapFromGrid(_singleBitmap, _singlePixels);
                RunSingleInference();
            }
        }

        private void UpdatePredictionsUi(double[] probabilities)
        {
            string[] labels = _network.Labels;
            var ranked = probabilities
                .Select((prob, index) => (Label: labels[index], Probability: prob * 100.0))
                .OrderByDescending(x => x.Probability)
                .Take(TopPredictionsCount)
                .ToList();

            for (int i = 0; i < TopPredictionsCount; i++)
            {
                if (i < ranked.Count)
                {
                    _topPredictions[i].Label = ranked[i].Label;
                    _topPredictions[i].Probability = ranked[i].Probability;
                }
                else
                {
                    _topPredictions[i].Label = "-";
                    _topPredictions[i].Probability = 0;
                }
            }

            if (ranked.Count > 0 && !_isMultiCharMode)
            {
                _currentPrediction = ranked[0].Label;
                PredictedCharText.Text = _currentPrediction;
                ConfidenceText.Text = $"Jistota: {ranked[0].Probability:F1} %";
            }
        }

        private void UpdateInspectorBitmaps(double[] input28, double[] featureMap28)
        {
            if (_previewBitmap != null)
            {
                byte[] buf = new byte[ModelInputSize * ModelInputSize * 4];
                for (int i = 0; i < 784; i++)
                {
                    byte v = (byte)Math.Clamp((int)Math.Round(input28[i] * 255), 0, 255);
                    int idx = i * 4;
                    buf[idx] = v;
                    buf[idx + 1] = v;
                    buf[idx + 2] = v;
                    buf[idx + 3] = 255;
                }
                _previewBitmap.WritePixels(new Int32Rect(0, 0, ModelInputSize, ModelInputSize), buf, ModelInputSize * 4, 0);
            }

            if (_featureMapBitmap != null)
            {
                byte[] buf = new byte[ModelInputSize * ModelInputSize * 4];
                for (int i = 0; i < 784; i++)
                {
                    double t = Math.Clamp(featureMap28[i], 0.0, 1.0);
                    byte r = (byte)Math.Round(t < 0.5 ? t * 2.0 * 20 : 20 + (t - 0.5) * 2.0 * 87);
                    byte g = (byte)Math.Round(t < 0.5 ? t * 2.0 * 150 : 150 + (t - 0.5) * 2.0 * 66);
                    byte b = (byte)Math.Round(t < 0.5 ? t * 2.0 * 140 : 140 + (t - 0.5) * 2.0 * 65);
                    int idx = i * 4;
                    buf[idx] = b;
                    buf[idx + 1] = g;
                    buf[idx + 2] = r;
                    buf[idx + 3] = 255;
                }
                _featureMapBitmap.WritePixels(new Int32Rect(0, 0, ModelInputSize, ModelInputSize), buf, ModelInputSize * 4, 0);
            }
        }

        private void ClearInspectorBitmaps()
        {
            byte[] empty = new byte[ModelInputSize * ModelInputSize * 4];
            for (int i = 3; i < empty.Length; i += 4) empty[i] = 255;
            _previewBitmap?.WritePixels(new Int32Rect(0, 0, ModelInputSize, ModelInputSize), empty, ModelInputSize * 4, 0);
            _featureMapBitmap?.WritePixels(new Int32Rect(0, 0, ModelInputSize, ModelInputSize), empty, ModelInputSize * 4, 0);
        }

        private void ResetPredictionDisplay()
        {
            _hasCanvasContent = false;
            _currentPrediction = "-";
            PredictedCharText.Text = "-";
            ConfidenceText.Text = "Jistota: 0.0 %";
            foreach (var item in _topPredictions)
            {
                item.Label = "-";
                item.Probability = 0;
            }
            ClearInspectorBitmaps();
        }

        #endregion

        #region Keyboard, Training & Custom Dataset

        private void Window_PreviewKeyDown(object sender, KeyEventArgs e)
        {
            if (e.Key == Key.Escape)
            {
                ClearExpression();
                this.Focus();
                e.Handled = true;
                return;
            }

            if (ExpressionBox.IsKeyboardFocusWithin)
            {
                if (e.Key == Key.Enter)
                {
                    CommitCurrentExpressionToHistory();
                    e.Handled = true;
                }
                return;
            }

            if (e.Key == Key.Enter)
            {
                AppendCurrentPredictionToExpression();
                e.Handled = true;
            }
            else if (e.Key == Key.Back)
            {
                BackspaceExpression();
                e.Handled = true;
            }
            else if (e.Key == Key.Delete)
            {
                ClearCanvas();
                e.Handled = true;
            }
        }

        private void Window_TextInput(object sender, TextCompositionEventArgs e)
        {
            if (_isMultiCharMode || ExpressionBox.IsKeyboardFocusWithin) return;
            if (string.IsNullOrEmpty(e.Text) || !_hasCanvasContent) return;

            string raw = e.Text.Trim();
            if (raw.Length != 1) return;

            string normalized = char.ToUpperInvariant(raw[0]).ToString();
            int labelIndex = _network.GetLabelIndex(normalized);
            if (labelIndex == -1) return;

            double[] input = ImagePreprocessor.NormalizeTo28x28(_singlePixels);
            _network.TrainWithReplay(input, labelIndex);
            _hasUnsavedTraining = true;

            _customSamples.Add(new CustomSample { Label = normalized, Pixels = input });
            SaveCustomSamples();
            UpdateCustomSamplesButton();

            RunSingleInference();
            StatusText.Text = $"Doučeno na znaku '{normalized}' a uloženo do vlastního datasetu";
        }

        private void LoadCustomSamples()
        {
            if (!File.Exists(CustomSamplesPath))
            {
                UpdateCustomSamplesButton();
                return;
            }

            try
            {
                var loaded = JsonSerializer.Deserialize<List<CustomSample>>(File.ReadAllText(CustomSamplesPath));
                if (loaded != null)
                {
                    _customSamples.Clear();
                    foreach (var s in loaded)
                    {
                        if (s.Pixels.Length != 784) continue;
                        int idx = _network.GetLabelIndex(s.Label);
                        if (idx != -1)
                        {
                            _customSamples.Add(s);
                            _network.AddToReplayBuffer(s.Pixels, idx);
                        }
                    }
                }
            }
            catch
            {
                // Ignore corrupted custom samples file
            }

            UpdateCustomSamplesButton();
        }

        private void SaveCustomSamples()
        {
            try
            {
                File.WriteAllText(CustomSamplesPath, JsonSerializer.Serialize(_customSamples));
            }
            catch
            {
                // Non-fatal
            }
        }

        private void UpdateCustomSamplesButton()
        {
            RetrainCustomButton.Content = $"Přetrénovat ({_customSamples.Count})";
        }

        private void RetrainCustom_Click(object sender, RoutedEventArgs e)
        {
            if (_network.ReplayBufferCount == 0)
            {
                StatusText.Text = "Zatím nemáš uložené žádné vlastní vzorky (doučuj klávesami).";
                this.Focus();
                return;
            }

            _network.RetrainOnBuffer(epochs: 4, learningRate: 0.001);
            _hasUnsavedTraining = true;
            if (!_isMultiCharMode) RunSingleInference();
            StatusText.Text = $"Síť přetrénována na {_network.ReplayBufferCount} vlastních vzorcích.";
            this.Focus();
        }

        #endregion

        #region Calculator & History

        private void AppendCurrentPredictionToExpression()
        {
            if (!_hasCanvasContent || _currentPrediction == "-") return;

            if (_isMultiCharMode)
            {
                CommitCurrentExpressionToHistory();
            }
            else
            {
                ExpressionBox.Text += _currentPrediction;
                ExpressionBox.CaretIndex = ExpressionBox.Text.Length;
                ClearCanvas();
            }
        }

        private void BackspaceExpression()
        {
            if (ExpressionBox.Text.Length > 0)
            {
                ExpressionBox.Text = ExpressionBox.Text[..^1];
                ExpressionBox.CaretIndex = ExpressionBox.Text.Length;
            }
        }

        private void ClearExpression()
        {
            ExpressionBox.Text = string.Empty;
        }

        private void ExpressionBox_TextChanged(object sender, TextChangedEventArgs e)
        {
            var eval = ExpressionEvaluator.Evaluate(ExpressionBox.Text, _variables);
            CalcResultText.Text = eval.DisplayText;
            CalcResultText.Foreground = eval.IsSuccess
                ? new SolidColorBrush(Color.FromRgb(48, 209, 88))
                : (eval.IsIncomplete
                    ? new SolidColorBrush(Color.FromRgb(142, 142, 147))
                    : new SolidColorBrush(Color.FromRgb(255, 105, 97)));

            RefreshVariablesText();
        }

        private void RefreshVariablesText()
        {
            if (_variables.Count == 0)
            {
                VariablesText.Text = "Proměnné: žádné";
                return;
            }

            var pairs = _variables
                .OrderBy(kv => kv.Key)
                .Select(kv => $"{kv.Key}={ExpressionEvaluator.FormatNumber(kv.Value)}");
            VariablesText.Text = $"Proměnné: {string.Join(", ", pairs)}";
        }

        private void CommitCurrentExpressionToHistory()
        {
            string expr = ExpressionBox.Text.Trim();
            if (string.IsNullOrEmpty(expr)) return;

            var eval = ExpressionEvaluator.Evaluate(expr, _variables);
            if (!eval.IsSuccess) return;

            _history.Insert(0, new HistoryItem { Expression = expr, ResultText = eval.DisplayText });
            if (_history.Count > 20) _history.RemoveAt(_history.Count - 1);
            RefreshVariablesText();
        }

        private void HistoryListBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            if (HistoryListBox.SelectedItem is HistoryItem item)
            {
                ExpressionBox.Text = item.Expression;
                ExpressionBox.CaretIndex = ExpressionBox.Text.Length;
                HistoryListBox.SelectedItem = null;
            }
        }

        private void AddCharButton_Click(object sender, RoutedEventArgs e)
        {
            AppendCurrentPredictionToExpression();
            this.Focus();
        }

        private void CommitExpression_Click(object sender, RoutedEventArgs e)
        {
            CommitCurrentExpressionToHistory();
            this.Focus();
        }

        private void BackspaceExpression_Click(object sender, RoutedEventArgs e)
        {
            BackspaceExpression();
            this.Focus();
        }

        private void ClearExpression_Click(object sender, RoutedEventArgs e)
        {
            ClearExpression();
            this.Focus();
        }

        #endregion

        #region Canvas & Weights Actions

        private void ClearCanvas()
        {
            Array.Clear(_singlePixels, 0, _singlePixels.Length);
            Array.Clear(_widePixels, 0, _widePixels.Length);
            RefreshBitmapFromGrid(_singleBitmap, _singlePixels);
            RefreshBitmapFromGrid(_wideBitmap, _widePixels);
            ResetPredictionDisplay();
        }

        private void ClearButton_Click(object sender, RoutedEventArgs e)
        {
            ClearCanvas();
            this.Focus();
        }

        private void LoadWeights_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter = "JSON soubory (*.json)|*.json|Všechny soubory (*.*)|*.*",
                Title = "Vyber soubor s natrénovanými váhami"
            };

            if (dialog.ShowDialog() == true)
            {
                if (_network.LoadWeights(dialog.FileName))
                {
                    _hasUnsavedTraining = false;
                    UpdateModelInfo($"Načten model: {System.IO.Path.GetFileName(dialog.FileName)}");
                    if (_isMultiCharMode) RunMultiCharInference();
                    else RunSingleInference();
                }
                else
                {
                    MessageBox.Show("Soubor s váhami nemá platný formát.", "Chyba načítání", MessageBoxButton.OK, MessageBoxImage.Warning);
                }
            }

            this.Focus();
        }

        private void SaveWeights_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new SaveFileDialog
            {
                Filter = "JSON soubory (*.json)|*.json",
                FileName = DefaultWeightsPath,
                Title = "Uložit natrénované váhy"
            };

            if (dialog.ShowDialog() == true)
            {
                _network.SaveWeights(dialog.FileName);
                _hasUnsavedTraining = false;
                StatusText.Text = $"Váhy uloženy do {System.IO.Path.GetFileName(dialog.FileName)}";
            }

            this.Focus();
        }

        private void Window_Closing(object sender, CancelEventArgs e)
        {
            if (_hasUnsavedTraining)
            {
                _network.SaveWeights(DefaultWeightsPath);
            }
        }

        #endregion
    }
}
