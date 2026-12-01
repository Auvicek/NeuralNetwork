using System;
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using Microsoft.Win32;

namespace neural_engine
{
    public class PredictionItem
    {
        public int Digit { get; set; }
        public double Probability { get; set; }
        public string PercentageText => $"{Probability:F1} %";
    }

    public partial class MainWindow : Window
    {
        private const int GridSize = 28;
        private const string DefaultWeightsPath = "weights.json";

        private readonly Rectangle[,] _pixelRectangles = new Rectangle[GridSize, GridSize];
        private readonly double[,] _pixelValues = new double[GridSize, GridSize];
        private readonly ObservableCollection<PredictionItem> _predictions = new();
        private readonly NeuralNetwork _network = new();
        private bool _isDrawing = false;

        public MainWindow()
        {
            InitializeComponent();
            InitializeGrid();
            InitializePredictionsList();
            _network.LoadWeights(DefaultWeightsPath);
        }

        private void InitializeGrid()
        {
            for (int y = 0; y < GridSize; y++)
            {
                for (int x = 0; x < GridSize; x++)
                {
                    var rect = new Rectangle
                    {
                        Fill = Brushes.Black,
                        Stroke = new SolidColorBrush(Color.FromRgb(25, 25, 25)),
                        StrokeThickness = 0.5
                    };
                    _pixelRectangles[y, x] = rect;
                    PixelGrid.Children.Add(rect);
                }
            }
        }

        private void InitializePredictionsList()
        {
            for (int i = 0; i < 10; i++)
            {
                _predictions.Add(new PredictionItem { Digit = i, Probability = 0 });
            }
            PredictionsList.ItemsSource = _predictions;
        }

        private void PixelGrid_MouseDown(object sender, MouseButtonEventArgs e)
        {
            this.Focus();
            _isDrawing = true;
            DrawAtMousePosition(e.GetPosition(PixelGrid));
        }

        private void PixelGrid_MouseMove(object sender, System.Windows.Input.MouseEventArgs e)
        {
            if (_isDrawing)
            {
                DrawAtMousePosition(e.GetPosition(PixelGrid));
            }
        }

        private void PixelGrid_MouseUp(object sender, MouseButtonEventArgs e)
        {
            _isDrawing = false;
        }

        private void DrawAtMousePosition(Point pos)
        {
            double cellWidth = PixelGrid.ActualWidth / GridSize;
            double cellHeight = PixelGrid.ActualHeight / GridSize;

            int centerX = (int)(pos.X / cellWidth);
            int centerY = (int)(pos.Y / cellHeight);

            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    int x = centerX + dx;
                    int y = centerY + dy;

                    if (x >= 0 && x < GridSize && y >= 0 && y < GridSize)
                    {
                        double distance = Math.Sqrt(dx * dx + dy * dy);
                        double addedIntensity = distance == 0 ? 1.0 : (distance == 1.0 ? 0.5 : 0.2);

                        _pixelValues[y, x] = Math.Min(1.0, _pixelValues[y, x] + addedIntensity);
                        byte colorVal = (byte)(_pixelValues[y, x] * 255);
                        _pixelRectangles[y, x].Fill = new SolidColorBrush(Color.FromRgb(colorVal, colorVal, colorVal));
                    }
                }
            }

            RunInference();
        }

        private void RunInference()
        {
            double[] centeredInput = CenterImage(_pixelValues);
            double[] probabilities = _network.Predict(centeredInput);

            int bestDigit = 0;
            double maxProb = -1;

            for (int i = 0; i < 10; i++)
            {
                double percent = probabilities[i] * 100.0;
                _predictions[i].Probability = percent;

                if (percent > maxProb)
                {
                    maxProb = percent;
                    bestDigit = i;
                }
            }

            PredictionsList.Items.Refresh();
            PredictedDigitText.Text = bestDigit.ToString();
            ConfidenceText.Text = $"Jistota: {maxProb:F1} %";
        }

        private double[] CenterImage(double[,] grid)
        {
            double sumX = 0, sumY = 0, totalMass = 0;

            for (int y = 0; y < GridSize; y++)
            {
                for (int x = 0; x < GridSize; x++)
                {
                    double val = grid[y, x];
                    sumX += x * val;
                    sumY += y * val;
                    totalMass += val;
                }
            }

            double[] flatOutput = new double[GridSize * GridSize];
            if (totalMass == 0) return flatOutput;

            int shiftX = (int)Math.Round(14.0 - (sumX / totalMass));
            int shiftY = (int)Math.Round(14.0 - (sumY / totalMass));

            for (int y = 0; y < GridSize; y++)
            {
                for (int x = 0; x < GridSize; x++)
                {
                    int newX = x + shiftX;
                    int newY = y + shiftY;

                    if (newX >= 0 && newX < GridSize && newY >= 0 && newY < GridSize)
                    {
                        flatOutput[newY * GridSize + newX] = grid[y, x];
                    }
                }
            }

            return flatOutput;
        }

        private void Window_KeyDown(object sender, KeyEventArgs e)
        {
            Key key = (e.Key == Key.ImeProcessed) ? e.ImeProcessedKey : e.Key;
            int digit = -1;

            if (key >= Key.D0 && key <= Key.D9)
            {
                digit = key - Key.D0;
            }
            else if (key >= Key.NumPad0 && key <= Key.NumPad9)
            {
                digit = key - Key.NumPad0;
            }

            if (digit != -1)
            {
                double[] centeredInput = CenterImage(_pixelValues);

                for (int i = 0; i < 20; i++)
                {
                    _network.Train(centeredInput, digit, 0.05);
                }

                RunInference();
            }
        }

        private void ClearButton_Click(object sender, RoutedEventArgs e)
        {
            for (int y = 0; y < GridSize; y++)
            {
                for (int x = 0; x < GridSize; x++)
                {
                    _pixelValues[y, x] = 0;
                    _pixelRectangles[y, x].Fill = Brushes.Black;
                }
            }

            foreach (var item in _predictions) item.Probability = 0;
            PredictionsList.Items.Refresh();
            PredictedDigitText.Text = "-";
            ConfidenceText.Text = "Jistota: 0.0 %";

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
                _network.LoadWeights(dialog.FileName);
                RunInference();
            }

            this.Focus();
        }

        private void Window_Closing(object sender, CancelEventArgs e)
        {
            _network.SaveWeights(DefaultWeightsPath);
        }
    }
}