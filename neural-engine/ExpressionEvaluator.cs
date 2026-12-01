using System;
using System.Collections.Generic;
using System.Globalization;

namespace neural_engine
{
    public readonly record struct EvaluationResult(
        bool IsSuccess,
        bool IsIncomplete,
        double Value,
        string DisplayText,
        string? AssignedVariable = null);

    public static class ExpressionEvaluator
    {
        public static EvaluationResult Evaluate(string? expression, IDictionary<string, double>? variables = null)
        {
            if (string.IsNullOrWhiteSpace(expression))
            {
                return new EvaluationResult(false, true, 0, "= 0");
            }

            string compact = expression.Replace(" ", string.Empty).Replace(',', '.');
            if (compact.Length == 0)
            {
                return new EvaluationResult(false, true, 0, "= 0");
            }

            try
            {
                string? assignVar = null;
                string exprPart = compact;

                int eqIndex = compact.IndexOf('=');
                if (eqIndex != -1)
                {
                    if (eqIndex != compact.LastIndexOf('='))
                    {
                        return new EvaluationResult(false, false, 0, "Chyba: Více znaků '='");
                    }

                    string left = compact[..eqIndex].ToUpperInvariant();
                    if (left.Length != 1 || left[0] < 'A' || left[0] > 'Z')
                    {
                        return new EvaluationResult(false, false, 0, "Chyba: Proměnná musí být A-Z");
                    }

                    assignVar = left;
                    exprPart = compact[(eqIndex + 1)..];
                    if (exprPart.Length == 0)
                    {
                        return new EvaluationResult(false, true, 0, $"{assignVar} = ...");
                    }
                }

                var tokens = Tokenize(exprPart, variables);
                if (tokens.Count == 0)
                {
                    return new EvaluationResult(false, true, 0, "= 0");
                }

                if (IsBinaryOperator(tokens[^1]) || tokens[^1] == "(")
                {
                    return new EvaluationResult(false, true, 0, assignVar != null ? $"{assignVar} = ..." : "= ...");
                }

                double result = EvaluateTokens(tokens);
                if (double.IsNaN(result) || double.IsInfinity(result))
                {
                    return new EvaluationResult(false, false, 0, "Chyba: Dělení nulou");
                }

                if (assignVar != null && variables != null)
                {
                    variables[assignVar] = result;
                }

                string formatted = FormatNumber(result);
                string display = assignVar != null ? $"{assignVar} = {formatted}" : $"= {formatted}";
                return new EvaluationResult(true, false, result, display, assignVar);
            }
            catch (DivideByZeroException)
            {
                return new EvaluationResult(false, false, 0, "Chyba: Dělení nulou");
            }
            catch (FormatException ex)
            {
                return new EvaluationResult(false, false, 0, ex.Message);
            }
        }

        public static string FormatNumber(double value)
        {
            return Math.Abs(value % 1.0) < 1e-9
                ? Math.Round(value).ToString(CultureInfo.InvariantCulture)
                : value.ToString("G10", CultureInfo.InvariantCulture);
        }

        private static List<string> Tokenize(string input, IDictionary<string, double>? variables)
        {
            var tokens = new List<string>();
            int i = 0;

            while (i < input.Length)
            {
                char c = input[i];

                bool isUnarySign = (c == '-' || c == '+') &&
                                   (tokens.Count == 0 || IsBinaryOperator(tokens[^1]) || tokens[^1] == "(");

                if (isUnarySign)
                {
                    if (c == '-')
                    {
                        // Represent unary minus as 0 - x using a high-precedence unary token 'u-'
                        tokens.Add("u-");
                    }
                    i++;
                    continue;
                }

                if (char.IsDigit(c) || c == '.')
                {
                    int start = i;
                    i++;
                    while (i < input.Length && (char.IsDigit(input[i]) || input[i] == '.'))
                    {
                        i++;
                    }

                    string numToken = input[start..i];
                    if (numToken == "." || !double.TryParse(numToken, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
                    {
                        throw new FormatException($"Chyba: Neplatné číslo ({numToken})");
                    }

                    // Implicit multiplication: e.g. 2(3+4) or )2
                    if (tokens.Count > 0 && tokens[^1] == ")")
                    {
                        tokens.Add("*");
                    }

                    tokens.Add(numToken);
                    continue;
                }

                if (char.IsLetter(c))
                {
                    string varName = char.ToUpperInvariant(c).ToString();
                    if (variables == null || !variables.TryGetValue(varName, out double varValue))
                    {
                        throw new FormatException($"Chyba: Neznámá proměnná '{varName}'");
                    }

                    // Implicit multiplication: e.g. 2A -> 2 * A
                    if (tokens.Count > 0 && (!IsOperatorOrOpenParen(tokens[^1])))
                    {
                        tokens.Add("*");
                    }

                    tokens.Add(varValue.ToString("R", CultureInfo.InvariantCulture));
                    i++;
                    continue;
                }

                if (c == '(')
                {
                    if (tokens.Count > 0 && !IsOperatorOrOpenParen(tokens[^1]))
                    {
                        tokens.Add("*");
                    }
                    tokens.Add("(");
                    i++;
                    continue;
                }

                if (c == ')')
                {
                    tokens.Add(")");
                    i++;
                    continue;
                }

                if (c is '+' or '-' or '*' or '/' or '^')
                {
                    if (tokens.Count == 0 || IsBinaryOperator(tokens[^1]) || tokens[^1] == "(")
                    {
                        throw new FormatException($"Chyba: Neočekávaný operátor '{c}'");
                    }
                    tokens.Add(c.ToString());
                    i++;
                    continue;
                }

                throw new FormatException($"Chyba: Neplatný znak '{c}'");
            }

            return tokens;
        }

        private static double EvaluateTokens(List<string> tokens)
        {
            var values = new Stack<double>();
            var ops = new Stack<string>();

            foreach (string token in tokens)
            {
                if (token == "(")
                {
                    ops.Push(token);
                }
                else if (token == ")")
                {
                    while (ops.Count > 0 && ops.Peek() != "(")
                    {
                        ApplyOperator(values, ops.Pop());
                    }
                    if (ops.Count == 0 || ops.Pop() != "(")
                    {
                        throw new FormatException("Chyba: Nespárované závorky");
                    }
                }
                else if (token == "u-" || IsBinaryOperator(token))
                {
                    while (ops.Count > 0 && ops.Peek() != "(" && ShouldPop(ops.Peek(), token))
                    {
                        ApplyOperator(values, ops.Pop());
                    }
                    ops.Push(token);
                }
                else
                {
                    values.Push(double.Parse(token, CultureInfo.InvariantCulture));
                }
            }

            while (ops.Count > 0)
            {
                string op = ops.Pop();
                if (op == "(")
                {
                    throw new FormatException("Chyba: Chybí uzavírací závorka");
                }
                ApplyOperator(values, op);
            }

            if (values.Count != 1)
            {
                throw new FormatException("Chyba: Neplatný výraz");
            }

            return values.Pop();
        }

        private static bool ShouldPop(string stackOp, string incomingOp)
        {
            int pStack = Precedence(stackOp);
            int pIn = Precedence(incomingOp);
            bool rightAssociative = incomingOp is "^" or "u-";
            return rightAssociative ? pStack > pIn : pStack >= pIn;
        }

        private static void ApplyOperator(Stack<double> values, string op)
        {
            if (op == "u-")
            {
                if (values.Count < 1) throw new FormatException("Chyba: Neúplný výraz");
                values.Push(-values.Pop());
                return;
            }

            if (values.Count < 2) throw new FormatException("Chyba: Neúplný výraz");
            double b = values.Pop();
            double a = values.Pop();

            double res = op switch
            {
                "+" => a + b,
                "-" => a - b,
                "*" => a * b,
                "/" => Math.Abs(b) < 1e-12 ? throw new DivideByZeroException() : a / b,
                "^" => Math.Pow(a, b),
                _ => throw new FormatException($"Chyba: Neznámý operátor '{op}'")
            };

            values.Push(res);
        }

        private static int Precedence(string op) => op switch
        {
            "+" or "-" => 1,
            "*" or "/" => 2,
            "^" => 3,
            "u-" => 4,
            _ => 0
        };

        private static bool IsBinaryOperator(string token) =>
            token is "+" or "-" or "*" or "/" or "^";

        private static bool IsOperatorOrOpenParen(string token) =>
            IsBinaryOperator(token) || token is "(" or "u-";
    }
}
