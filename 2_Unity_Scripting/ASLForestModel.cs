using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace ASLGuideAttempt
{
    public sealed class ASLForestModel
    {
        private sealed class Node
        {
            // For a split: Feature selects one of the 42 inputs and Threshold
            // selects Left or Right. A negative Feature marks a leaf.
            public int Feature;
            public float Threshold;
            public int Left;
            public int Right;
            // Leaves hold only non-zero class votes, indexed into the shared labels array.
            public byte[] ClassIds;
            public float[] Probabilities;
        }

        private sealed class Tree
        {
            public Node[] Nodes;
        }

        private Tree[] trees;
        private string[] labels;

        public static IEnumerator Load(string relativePath, Action<ASLForestModel, string> completed)
        {
            // Unity packages StreamingAssets differently by platform, so load through
            // UnityWebRequest rather than assuming this is a normal disk file.
            string uri = Path.Combine(Application.streamingAssetsPath, relativePath).Replace("\\", "/");
            using (UnityWebRequest request = UnityWebRequest.Get(uri))
            {
                yield return request.SendWebRequest();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    completed(null, "Could not load classifier: " + request.error);
                    yield break;
                }

                try
                {
                    completed(Parse(request.downloadHandler.data), null);
                }
                catch (Exception exception)
                {
                    completed(null, "Classifier file is invalid: " + exception.Message);
                }
            }
        }

        private static ASLForestModel Parse(byte[] bytes)
        {
            // This parser mirrors export_unity_forest.py's little-endian ASLF format.
            // BinaryReader reads the integer and float fields in the same byte order.
            using (var stream = new MemoryStream(bytes, false))
            using (var reader = new BinaryReader(stream, Encoding.UTF8))
            {
                if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "ASLF")
                    throw new InvalidDataException("Bad ASL forest signature.");

                var result = new ASLForestModel();
                // Header: uint16 class count, then UTF-8 labels prefixed by uint16 byte lengths.
                int classCount = reader.ReadUInt16();
                if (classCount < 2 || classCount > 255)
                    throw new InvalidDataException("Invalid class count.");
                result.labels = new string[classCount];
                for (int i = 0; i < classCount; i++)
                    result.labels[i] = Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadUInt16()));

                // Next is a uint32 tree count; each tree starts with its uint32 node count.
                int treeCount = reader.ReadInt32();
                if (treeCount < 1 || treeCount > 10000)
                    throw new InvalidDataException("Invalid tree count.");
                result.trees = new Tree[treeCount];
                for (int t = 0; t < treeCount; t++)
                {
                    int nodeCount = reader.ReadInt32();
                    if (nodeCount < 1 || nodeCount > 1000000)
                        throw new InvalidDataException("Invalid node count.");
                    var tree = new Tree { Nodes = new Node[nodeCount] };
                    for (int n = 0; n < nodeCount; n++)
                    {
                        // Common node fields are feature, threshold, left child, right child.
                        var node = new Node
                        {
                            Feature = reader.ReadInt32(),
                            Threshold = reader.ReadSingle(),
                            Left = reader.ReadInt32(),
                            Right = reader.ReadInt32()
                        };
                        int distributionCount = reader.ReadByte();
                        if (distributionCount > 0)
                        {
                            // Leaf payload: byte pair count, then sparse (class index, probability) pairs.
                            // Internal split records have a zero reserved byte instead.
                            node.ClassIds = new byte[distributionCount];
                            node.Probabilities = new float[distributionCount];
                            for (int j = 0; j < distributionCount; j++)
                            {
                                node.ClassIds[j] = reader.ReadByte();
                                node.Probabilities[j] = reader.ReadSingle();
                            }
                        }
                        else if (node.Feature < 0)
                        {
                            throw new InvalidDataException("A leaf has no class probabilities.");
                        }
                        tree.Nodes[n] = node;
                    }
                    result.trees[t] = tree;
                }
                if (stream.Position != stream.Length)
                    // Reject mismatched/truncated format versions instead of silently ignoring data.
                    throw new InvalidDataException("Unexpected data after the forest.");
                return result;
            }
        }

        public bool TryPredict(float[] features, out string label, out float confidence)
        {
            label = null;
            confidence = 0f;
            if (features == null || features.Length != 42 || trees == null || trees.Length == 0)
                return false;

            var votes = new float[labels.Length];
            foreach (Tree tree in trees)
            {
                // Start at root node zero and follow thresholds until this tree reaches a leaf.
                int nodeIndex = 0;
                int steps = 0;
                while (steps++ <= tree.Nodes.Length)
                {
                    Node node = tree.Nodes[nodeIndex];
                    if (node.Feature < 0)
                    {
                        // Add this leaf's class distribution to the forest-wide vote totals.
                        for (int j = 0; j < node.ClassIds.Length; j++)
                            votes[node.ClassIds[j]] += node.Probabilities[j];
                        break;
                    }

                    if (node.Feature >= features.Length)
                        return false;
                    nodeIndex = features[node.Feature] <= node.Threshold ? node.Left : node.Right;
                    if (nodeIndex < 0 || nodeIndex >= tree.Nodes.Length)
                        return false;
                }
            }

            int best = 0;
            for (int i = 1; i < votes.Length; i++)
                if (votes[i] > votes[best]) best = i;
            label = labels[best];
            // Exported leaf distributions are summed across trees; averaging gives a
            // forest-level score on a 0..1 scale (used as confidence by the demos).
            confidence = votes[best] / trees.Length;
            return true;
        }
    }
}
