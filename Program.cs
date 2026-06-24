using System.Globalization;
using Microsoft.ML;
using Microsoft.ML.Data;

public class MovieData
{
    [LoadColumn(0)]
    public string Tytul { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string Gatunek { get; set; } = string.Empty;

    [LoadColumn(2)]
    public bool Lubiany { get; set; }

    [LoadColumn(3)]
    public float Rok { get; set; }

    [LoadColumn(4)]
    public float Ocena { get; set; }

    [LoadColumn(5)]
    public string Rezyser { get; set; } = string.Empty;
}

public class MoviePrediction
{
    [ColumnName("PredictedLabel")]
    public bool Prediction { get; set; }

    public float Score { get; set; }
}

public class ClusterPrediction
{
    [ColumnName("PredictedLabel")]
    public uint PredictedClusterId { get; set; }

    [ColumnName("Score")]
    public float[] Distances { get; set; } = Array.Empty<float>();
}

class Program
{
    static void Main(string[] args)
    {
        MLContext mlContext = new MLContext();

        string dataPath = "filmy.csv";

        IDataView dataView = mlContext.Data.LoadFromTextFile<MovieData>(
            path: dataPath,
            hasHeader: true,
            separatorChar: ',');

        // ============================================================
        // 1. KLASTERYZACJA — k-Means
        // ============================================================

        var clusterPipeline = mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "GatunekEncoded",
                inputColumnName: nameof(MovieData.Gatunek))
            .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "RezyserEncoded",
                inputColumnName: nameof(MovieData.Rezyser)))
            .Append(mlContext.Transforms.Concatenate(
                "Features",
                "GatunekEncoded",
                "RezyserEncoded",
                nameof(MovieData.Rok),
                nameof(MovieData.Ocena)))
            .Append(mlContext.Clustering.Trainers.KMeans(
                featureColumnName: "Features",
                numberOfClusters: 5));

        var clusterModel = clusterPipeline.Fit(dataView);

        var clusterEngine = mlContext.Model.CreatePredictionEngine<MovieData, ClusterPrediction>(clusterModel);

        var nowyFilmPrzyklad = new MovieData
        {
            Tytul = "Testowa Komedia",
            Gatunek = "Komedia",
            Rok = 2011,
            Ocena = 7.1f,
            Rezyser = "Nolan"
        };

        var clusterResult = clusterEngine.Predict(nowyFilmPrzyklad);

        Console.WriteLine("=== Klasteryzacja k-Means ===");
        Console.WriteLine($"Film '{nowyFilmPrzyklad.Tytul}' trafił do klastra: {clusterResult.PredictedClusterId}");

        Console.WriteLine("Odległości do klastrów:");
        foreach (var distance in clusterResult.Distances)
        {
            Console.WriteLine(distance);
        }

        Console.WriteLine();


        // ============================================================
        // 2. PODZIAŁ DANYCH NA TRENINGOWE I TESTOWE
        // ============================================================

        var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
        var trainData = split.TrainSet;
        var testData = split.TestSet;


        // ============================================================
        // 3. PIPELINE DO KLASYFIKACJI BINARNEJ
        // ============================================================

        var pipeline = mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "GatunekEncoded",
                inputColumnName: nameof(MovieData.Gatunek))
            .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                outputColumnName: "RezyserEncoded",
                inputColumnName: nameof(MovieData.Rezyser)))
            .Append(mlContext.Transforms.Concatenate(
                "Features",
                "GatunekEncoded",
                "RezyserEncoded",
                nameof(MovieData.Rok),
                nameof(MovieData.Ocena)))
            .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(MovieData.Lubiany),
                featureColumnName: "Features"));


        // ============================================================
        // 4. TRENING MODELU
        // ============================================================

        var model = pipeline.Fit(trainData);

        Console.WriteLine("=== Klasyfikacja binarna ===");
        Console.WriteLine("Model wytrenowany!");


        // ============================================================
        // 5. OCENA MODELU NA DANYCH TESTOWYCH
        // ============================================================

        var predictions = model.Transform(testData);

        var metrics = mlContext.BinaryClassification.Evaluate(
            data: predictions,
            labelColumnName: nameof(MovieData.Lubiany),
            scoreColumnName: "Score");

        Console.WriteLine($"Accuracy:  {metrics.Accuracy:F2}");
        Console.WriteLine($"Precision: {metrics.PositivePrecision:F2}");
        Console.WriteLine($"Recall:    {metrics.PositiveRecall:F2}");

        Console.WriteLine();


        // ============================================================
        // 6. ZAPIS MODELU DO PLIKU
        // ============================================================

        mlContext.Model.Save(model, trainData.Schema, "ModelFilmy.zip");

        Console.WriteLine("Model zapisany do pliku ModelFilmy.zip");
        Console.WriteLine();


        // ============================================================
        // 7. PREDYKCJA DLA PRZYKŁADOWEGO FILMU
        // ============================================================

        var predEngine = mlContext.Model.CreatePredictionEngine<MovieData, MoviePrediction>(model);

        var nowyFilm = new MovieData
        {
            Tytul = "Testowy Horror",
            Gatunek = "Horror",
            Rok = 2020,
            Ocena = 7.5f,
            Rezyser = "Wan"
        };

        var wynik = predEngine.Predict(nowyFilm);

        Console.WriteLine("=== Przykładowa predykcja ===");
        Console.WriteLine($"Czy film '{nowyFilm.Tytul}' będzie lubiany? {wynik.Prediction} (Score: {wynik.Score})");
        Console.WriteLine();


        // ============================================================
        // 8. INTERAKTYWNE WPROWADZANIE DANYCH
        // ============================================================

        Console.WriteLine("Wpisz 'exit' w tytule filmu, aby zakończyć.");
        Console.WriteLine();

        while (true)
        {
            Console.Write("Tytuł: ");
            string tytul = Console.ReadLine() ?? "";

            if (tytul.ToLower() == "exit")
            {
                break;
            }

            Console.Write("Gatunek, np. Horror, Komedia, Akcja: ");
            string gatunek = Console.ReadLine() ?? "";

            Console.Write("Rok: ");
            int rok;
            while (!int.TryParse(Console.ReadLine(), out rok))
            {
                Console.Write("Błędna wartość. Podaj liczbę całkowitą: ");
            }

            Console.Write("Ocena, np. 7.5 albo 7,5: ");
            float ocena;
            while (!TryParseFloat(Console.ReadLine(), out ocena))
            {
                Console.Write("Błędna wartość. Podaj liczbę zmiennoprzecinkową: ");
            }

            Console.Write("Reżyser, np. Spielberg: ");
            string rezyser = Console.ReadLine() ?? "";

            var userFilm = new MovieData
            {
                Tytul = tytul,
                Gatunek = gatunek,
                Rok = rok,
                Ocena = ocena,
                Rezyser = rezyser
            };

            var result = predEngine.Predict(userFilm);
            var userClusterResult = clusterEngine.Predict(userFilm);

            Console.WriteLine();
            Console.WriteLine($"Przewidywany wynik: {result.Prediction} (Score: {result.Score})");
            Console.WriteLine($"Film trafił do klastra: {userClusterResult.PredictedClusterId}");
            Console.WriteLine();
        }
    }

    static bool TryParseFloat(string? input, out float value)
    {
        input = input?.Replace(',', '.');

        return float.TryParse(
            input,
            NumberStyles.Float,
            CultureInfo.InvariantCulture,
            out value);
    }
}