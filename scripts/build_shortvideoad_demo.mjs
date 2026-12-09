#!/usr/bin/env node

import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, "..");

function parseArgs(argv) {
  const options = {
    source: path.join(REPO_ROOT, "data", "ShortVideoAD"),
    output: path.join(REPO_ROOT, "data", "ShortVideoAD-demo"),
    fraction: 0.05,
    minSessions: 3,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const argument = argv[i];
    if (argument === "--source") {
      options.source = path.resolve(argv[++i]);
    } else if (argument === "--output") {
      options.output = path.resolve(argv[++i]);
    } else if (argument === "--fraction") {
      options.fraction = Number(argv[++i]);
    } else if (argument === "--min-sessions") {
      options.minSessions = Number(argv[++i]);
    } else if (argument === "--help") {
      console.log(
        "Usage: node --max-old-space-size=4096 scripts/build_shortvideoad_demo.mjs " +
          "[--fraction 0.05] [--min-sessions 3] [--source DIR] [--output DIR]",
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${argument}`);
    }
  }

  if (!(options.fraction > 0 && options.fraction <= 1)) {
    throw new Error("--fraction must be in (0, 1].");
  }
  if (!Number.isInteger(options.minSessions) || options.minSessions < 1) {
    throw new Error("--min-sessions must be a positive integer.");
  }
  return options;
}

async function loadJson(file) {
  return JSON.parse(await readFile(file, "utf8"));
}

async function writeJson(file, value) {
  await writeFile(file, `${JSON.stringify(value)}\n`);
}

function sourceFile(source, suffix) {
  return path.join(source, `ShortVideoAD.${suffix}.json`);
}

function outputFile(output, suffix) {
  return path.join(output, `ShortVideoAD-demo.${suffix}.json`);
}

function countPrefixAtOrBefore(timestamps, cutoffMs) {
  let low = 0;
  let high = timestamps.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (Date.parse(timestamps[middle]) <= cutoffMs) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

function renumberSessions(sessionIds) {
  const result = [];
  let previous = null;
  let current = 0;
  for (const sessionId of sessionIds) {
    if (sessionId !== previous) {
      current += 1;
      previous = sessionId;
    }
    result.push(current);
  }
  return result;
}

function validateAligned(outputData, itemCount, minSessions) {
  const userIds = Object.keys(outputData.inter);
  for (let expected = 0; expected < userIds.length; expected += 1) {
    if (userIds[expected] !== String(expected)) {
      throw new Error("Demo user identifiers are not contiguous.");
    }
  }

  for (const userId of userIds) {
    const lengths = [
      outputData.inter[userId].length,
      outputData.behavior[userId].length,
      outputData.session[userId].length,
      outputData.time[userId].length,
    ];
    if (!lengths.every((length) => length === lengths[0])) {
      throw new Error(`Misaligned event arrays for user ${userId}: ${lengths}.`);
    }
    if (new Set(outputData.session[userId]).size < minSessions) {
      throw new Error(`User ${userId} has fewer than ${minSessions} sessions.`);
    }
    for (const itemId of outputData.inter[userId]) {
      if (!Number.isInteger(itemId) || itemId < 0 || itemId >= itemCount) {
        throw new Error(`Invalid remapped item ${itemId} for user ${userId}.`);
      }
    }
    for (let i = 1; i < outputData.time[userId].length; i += 1) {
      if (outputData.time[userId][i] < outputData.time[userId][i - 1]) {
        throw new Error(`Timestamps are not ordered for user ${userId}.`);
      }
    }
  }
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  await mkdir(options.output, { recursive: true });

  console.log("Loading timestamps...");
  const allTimes = await loadJson(sourceFile(options.source, "SMB.time"));
  let minTimeMs = Number.POSITIVE_INFINITY;
  let maxTimeMs = Number.NEGATIVE_INFINITY;
  for (const timestamps of Object.values(allTimes)) {
    if (timestamps.length === 0) {
      continue;
    }
    minTimeMs = Math.min(minTimeMs, Date.parse(timestamps[0]));
    maxTimeMs = Math.max(maxTimeMs, Date.parse(timestamps[timestamps.length - 1]));
  }
  if (!Number.isFinite(minTimeMs) || !Number.isFinite(maxTimeMs)) {
    throw new Error("No valid timestamps were found.");
  }

  const cutoffMs = minTimeMs + (maxTimeMs - minTimeMs) * options.fraction;
  const prefixLengths = {};
  for (const [userId, timestamps] of Object.entries(allTimes)) {
    prefixLengths[userId] = countPrefixAtOrBefore(timestamps, cutoffMs);
  }

  console.log("Loading session identifiers...");
  const allSessions = await loadJson(sourceFile(options.source, "SMB.session"));
  const retainedOldUsers = Object.keys(prefixLengths)
    .filter((userId) => {
      const length = prefixLengths[userId];
      if (length === 0) {
        return false;
      }
      return new Set(allSessions[userId].slice(0, length)).size >= options.minSessions;
    })
    .sort((left, right) => Number(left) - Number(right));

  const outputData = {
    inter: {},
    behavior: {},
    session: {},
    time: {},
  };
  const oldToNewUser = new Map();
  retainedOldUsers.forEach((oldUserId, newUserId) => {
    const newKey = String(newUserId);
    const length = prefixLengths[oldUserId];
    oldToNewUser.set(oldUserId, newKey);
    outputData.time[newKey] = allTimes[oldUserId].slice(0, length);
    outputData.session[newKey] = renumberSessions(
      allSessions[oldUserId].slice(0, length),
    );
  });

  console.log("Loading behavior states...");
  const allBehaviors = await loadJson(sourceFile(options.source, "SMB.behavior"));
  const behaviorNames = {
    p3s: "play",
    play: "play",
    click: "click",
    cvr: "conversion",
    conversion: "conversion",
  };
  for (const [oldUserId, newUserId] of oldToNewUser.entries()) {
    outputData.behavior[newUserId] = allBehaviors[oldUserId]
      .slice(0, prefixLengths[oldUserId])
      .map((behavior) => {
        const normalized = behaviorNames[behavior];
        if (normalized === undefined) {
          throw new Error(`Unknown behavior label: ${behavior}.`);
        }
        return normalized;
      });
  }

  console.log("Loading interactions and remapping items...");
  const allInteractions = await loadJson(sourceFile(options.source, "SMB.inter"));
  const retainedOldItems = new Set();
  for (const [oldUserId, newUserId] of oldToNewUser.entries()) {
    const interactions = allInteractions[oldUserId].slice(
      0,
      prefixLengths[oldUserId],
    );
    outputData.inter[newUserId] = interactions;
    for (const itemId of interactions) {
      retainedOldItems.add(String(itemId));
    }
  }

  const orderedOldItems = [...retainedOldItems].sort(
    (left, right) => Number(left) - Number(right),
  );
  const oldToNewItem = new Map(
    orderedOldItems.map((oldItemId, newItemId) => [oldItemId, newItemId]),
  );
  for (const userId of Object.keys(outputData.inter)) {
    outputData.inter[userId] = outputData.inter[userId].map((oldItemId) => {
      const newItemId = oldToNewItem.get(String(oldItemId));
      if (newItemId === undefined) {
        throw new Error(`Missing item remapping for ${oldItemId}.`);
      }
      return newItemId;
    });
  }

  console.log("Subsetting item metadata and semantic identifiers...");
  const allIndices = await loadJson(sourceFile(options.source, "index"));
  const allItems = await loadJson(sourceFile(options.source, "item"));
  const demoIndices = {};
  const demoItems = {};
  for (const [oldItemId, newItemId] of oldToNewItem.entries()) {
    const newKey = String(newItemId);
    demoIndices[newKey] = allIndices[oldItemId];
    demoItems[newKey] = allItems[oldItemId] ?? [];
    if (demoIndices[newKey] === undefined) {
      throw new Error(`Missing semantic identifier for item ${oldItemId}.`);
    }
  }

  validateAligned(outputData, orderedOldItems.length, options.minSessions);

  await Promise.all([
    writeJson(outputFile(options.output, "SMB.inter"), outputData.inter),
    writeJson(outputFile(options.output, "SMB.behavior"), outputData.behavior),
    writeJson(outputFile(options.output, "SMB.session"), outputData.session),
    writeJson(outputFile(options.output, "SMB.time"), outputData.time),
    writeJson(outputFile(options.output, "index"), demoIndices),
    writeJson(outputFile(options.output, "item"), demoItems),
    writeJson(outputFile(options.output, "behavior_level"), {
      play: 0,
      click: 1,
      conversion: 2,
    }),
  ]);

  const interactions = Object.values(outputData.inter).reduce(
    (total, values) => total + values.length,
    0,
  );
  const behaviorCounts = { play: 0, click: 0, conversion: 0 };
  for (const behaviors of Object.values(outputData.behavior)) {
    for (const behavior of behaviors) {
      behaviorCounts[behavior] += 1;
    }
  }
  const metadata = {
    name: "ShortVideoAD-demo",
    construction: "global chronological prefix of the processed ShortVideoAD data",
    source_time_start: new Date(minTimeMs).toISOString(),
    source_time_end: new Date(maxTimeMs).toISOString(),
    cutoff_time: new Date(cutoffMs).toISOString(),
    requested_time_fraction: options.fraction,
    post_sample_filter: {
      minimum_sessions_per_user: options.minSessions,
      note: "The source data had already undergone user-item 5-core filtering; the chronological demo subset is not asserted to retain the 5-core property.",
    },
    users: retainedOldUsers.length,
    items: orderedOldItems.length,
    interactions,
    behavior_counts: behaviorCounts,
    behavior_labels_normalized: {
      p3s: "play",
      cvr: "conversion",
    },
    intended_use:
      "anonymous-review schema and pipeline demonstration; not a replacement benchmark for the full dataset",
  };
  await writeJson(
    path.join(options.output, "ShortVideoAD-demo.metadata.json"),
    metadata,
  );

  console.log(JSON.stringify(metadata, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
