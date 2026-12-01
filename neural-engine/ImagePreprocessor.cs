using System;
using System.Collections.Generic;
using System.Linq;

namespace neural_engine
{
    public readonly record struct SegmentedCharacter(int MinX, int MinY, int MaxX, int MaxY, double[] Pixels28x28);

    public static class ImagePreprocessor
    {
        public const int TargetSize = 28;

        /// <summary>
        /// Crops a drawn character to its bounding box, scales it proportionally into 20x20,
        /// and centers its center of mass inside a 28x28 array (matching MNIST/EMNIST).
        /// </summary>
        public static double[] NormalizeTo28x28(double[,] grid)
        {
            int height = grid.GetLength(0);
            int width = grid.GetLength(1);
            return NormalizeRegionTo28x28(grid, 0, 0, width - 1, height - 1);
        }

        public static double[] NormalizeRegionTo28x28(double[,] grid, int regionMinX, int regionMinY, int regionMaxX, int regionMaxY)
        {
            int minX = int.MaxValue, minY = int.MaxValue;
            int maxX = -1, maxY = -1;

            for (int y = regionMinY; y <= regionMaxY; y++)
            {
                for (int x = regionMinX; x <= regionMaxX; x++)
                {
                    if (grid[y, x] > 0.05)
                    {
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                    }
                }
            }

            double[] output = new double[TargetSize * TargetSize];
            if (maxX < minX || maxY < minY) return output;

            int boxWidth = maxX - minX + 1;
            int boxHeight = maxY - minY + 1;
            const double targetMaxDim = 20.0;
            double scale = targetMaxDim / Math.Max(boxWidth, boxHeight);

            int scaledW = Math.Max(1, (int)Math.Round(boxWidth * scale));
            int scaledH = Math.Max(1, (int)Math.Round(boxHeight * scale));
            double[,] scaled = new double[scaledH, scaledW];

            for (int sy = 0; sy < scaledH; sy++)
            {
                double srcY = minY + (sy + 0.5) / scale - 0.5;
                for (int sx = 0; sx < scaledW; sx++)
                {
                    double srcX = minX + (sx + 0.5) / scale - 0.5;
                    scaled[sy, sx] = SampleBilinear(grid, srcX, srcY, regionMinX, regionMinY, regionMaxX, regionMaxY);
                }
            }

            double sumX = 0, sumY = 0, totalMass = 0;
            for (int y = 0; y < scaledH; y++)
            {
                for (int x = 0; x < scaledW; x++)
                {
                    double val = scaled[y, x];
                    sumX += x * val;
                    sumY += y * val;
                    totalMass += val;
                }
            }

            if (totalMass <= 0) return output;

            double comX = sumX / totalMass;
            double comY = sumY / totalMass;
            int offsetX = (int)Math.Round(13.5 - comX);
            int offsetY = (int)Math.Round(13.5 - comY);

            for (int y = 0; y < scaledH; y++)
            {
                int destY = y + offsetY;
                if (destY < 0 || destY >= TargetSize) continue;

                for (int x = 0; x < scaledW; x++)
                {
                    int destX = x + offsetX;
                    if (destX >= 0 && destX < TargetSize)
                    {
                        output[destY * TargetSize + destX] = Math.Clamp(scaled[y, x], 0.0, 1.0);
                    }
                }
            }

            return output;
        }

        /// <summary>
        /// Segments a wide multi-character canvas into individual characters ordered left-to-right.
        /// Uses 8-connected components and merges vertically stacked strokes with strong horizontal overlap.
        /// </summary>
        public static List<SegmentedCharacter> SegmentCharacters(double[,] grid)
        {
            int height = grid.GetLength(0);
            int width = grid.GetLength(1);
            bool[,] visited = new bool[height, width];
            var components = new List<(int MinX, int MinY, int MaxX, int MaxY, int PixelCount)>();

            var queue = new Queue<(int X, int Y)>();
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    if (visited[y, x] || grid[y, x] <= 0.08) continue;

                    int minX = x, maxX = x, minY = y, maxY = y, count = 0;
                    visited[y, x] = true;
                    queue.Enqueue((x, y));

                    while (queue.Count > 0)
                    {
                        var (cx, cy) = queue.Dequeue();
                        count++;
                        if (cx < minX) minX = cx;
                        if (cx > maxX) maxX = cx;
                        if (cy < minY) minY = cy;
                        if (cy > maxY) maxY = cy;

                        for (int dy = -1; dy <= 1; dy++)
                        {
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                if (dx == 0 && dy == 0) continue;
                                int nx = cx + dx;
                                int ny = cy + dy;
                                if (nx >= 0 && nx < width && ny >= 0 && ny < height &&
                                    !visited[ny, nx] && grid[ny, nx] > 0.08)
                                {
                                    visited[ny, nx] = true;
                                    queue.Enqueue((nx, ny));
                                }
                            }
                        }
                    }

                    // Filter out tiny stray dots
                    if (count >= 4)
                    {
                        components.Add((minX, minY, maxX, maxY, count));
                    }
                }
            }

            if (components.Count == 0) return new List<SegmentedCharacter>();

            // Sort left-to-right and merge components that belong to the same character (e.g. multi-stroke '+', '=', 'A')
            components.Sort((a, b) => a.MinX.CompareTo(b.MinX));
            var merged = new List<(int MinX, int MinY, int MaxX, int MaxY)>();

            foreach (var comp in components)
            {
                if (merged.Count == 0)
                {
                    merged.Add((comp.MinX, comp.MinY, comp.MaxX, comp.MaxY));
                    continue;
                }

                var prev = merged[^1];
                int overlapX = Math.Min(prev.MaxX, comp.MaxX) - Math.Max(prev.MinX, comp.MinX) + 1;
                int minWidth = Math.Min(prev.MaxX - prev.MinX + 1, comp.MaxX - comp.MinX + 1);

                if (overlapX > 0 && overlapX >= minWidth * 0.45)
                {
                    merged[^1] = (
                        Math.Min(prev.MinX, comp.MinX),
                        Math.Min(prev.MinY, comp.MinY),
                        Math.Max(prev.MaxX, comp.MaxX),
                        Math.Max(prev.MaxY, comp.MaxY)
                    );
                }
                else
                {
                    merged.Add((comp.MinX, comp.MinY, comp.MaxX, comp.MaxY));
                }
            }

            var result = new List<SegmentedCharacter>(merged.Count);
            foreach (var box in merged)
            {
                double[] pixels = NormalizeRegionTo28x28(grid, box.MinX, box.MinY, box.MaxX, box.MaxY);
                result.Add(new SegmentedCharacter(box.MinX, box.MinY, box.MaxX, box.MaxY, pixels));
            }

            return result;
        }

        private static double SampleBilinear(double[,] grid, double x, double y, int minX, int minY, int maxX, int maxY)
        {
            int x0 = (int)Math.Floor(x);
            int y0 = (int)Math.Floor(y);
            int x1 = x0 + 1;
            int y1 = y0 + 1;

            double wx = x - x0;
            double wy = y - y0;

            double v00 = GetSafe(grid, x0, y0, minX, minY, maxX, maxY);
            double v10 = GetSafe(grid, x1, y0, minX, minY, maxX, maxY);
            double v01 = GetSafe(grid, x0, y1, minX, minY, maxX, maxY);
            double v11 = GetSafe(grid, x1, y1, minX, minY, maxX, maxY);

            double top = v00 * (1.0 - wx) + v10 * wx;
            double bottom = v01 * (1.0 - wx) + v11 * wx;
            return top * (1.0 - wy) + bottom * wy;
        }

        private static double GetSafe(double[,] grid, int x, int y, int minX, int minY, int maxX, int maxY)
        {
            if (x < minX || x > maxX || y < minY || y > maxY) return 0.0;
            return grid[y, x];
        }
    }
}
