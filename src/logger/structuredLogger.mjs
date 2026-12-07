import fs from 'node:fs';
import path from 'node:path';
import { EventEmitter } from 'node:events';

const LEVEL_PRIORITY = {
  DEBUG: 10,
  INFO: 20,
  WARN: 30,
  ERROR: 40,
  CRITICAL: 50,
};

export class StructuredLogger extends EventEmitter {
  constructor(runId, runDir) {
    super();
    this.runId = runId;
    this.runDir = runDir;
    fs.mkdirSync(runDir, { recursive: true });
    this.jsonlPath = path.join(runDir, 'events.jsonl');
    this.tracePath = path.join(runDir, 'trace.log');
    this.startedAt = Date.now();
    this.seq = 0;
    this.entries = [];

    // If reopening an existing run, hydrate existing log sequence
    if (fs.existsSync(this.jsonlPath)) {
      const raw = fs.readFileSync(this.jsonlPath, 'utf8').trim();
      if (raw) {
        for (const line of raw.split('\n')) {
          try {
            const parsed = JSON.parse(line);
            this.entries.push(parsed);
            if (typeof parsed.seq === 'number' && parsed.seq > this.seq) {
              this.seq = parsed.seq;
            }
          } catch {
            // Skip malformed trailing line
          }
        }
      }
    }
  }

  log({
    level = 'INFO',
    phase = 'SYSTEM',
    iteration = 0,
    agentId = 'lead-coordinator',
    event = 'log.message',
    message = '',
    durationMs = null,
    location = null,
    fault = null,
    data = null,
  }) {
    this.seq += 1;
    const now = Date.now();
    const entry = {
      seq: this.seq,
      id: `evt_${String(this.seq).padStart(6, '0')}`,
      ts: new Date(now).toISOString(),
      elapsedMs: now - this.startedAt,
      runId: this.runId,
      iteration,
      phase,
      agentId,
      level: level.toUpperCase(),
      event,
      message,
      durationMs,
      location,
      fault,
      data,
    };

    this.entries.push(entry);

    // 1. Append machine-readable JSONL
    fs.appendFileSync(this.jsonlPath, JSON.stringify(entry) + '\n', 'utf8');

    // 2. Append human-readable trace.log
    const iterTag = `iter=${String(iteration).padStart(2, '0')}`;
    const phaseTag = phase.padEnd(11, ' ');
    const agentTag = String(agentId || 'system').padEnd(17, ' ');
    const lvlTag = entry.level.padEnd(5, ' ');
    const durTag = durationMs !== null ? ` (${durationMs}ms)` : '';
    let traceLine = `[${entry.ts}] [${entry.id}] [${lvlTag}] [${iterTag}] [${phaseTag}] [${agentTag}] (${event}) ${message}${durTag}`;
    if (location) {
      const locParts = [];
      if (location.file) locParts.push(`${location.file}${location.line ? `:${location.line}` : ''}`);
      if (location.command) locParts.push(`cmd="${location.command}"`);
      if (location.artifactPath) locParts.push(`artifact=${location.artifactPath}`);
      if (locParts.length) traceLine += `\n    @location: ${locParts.join(' | ')}`;
    }
    if (fault) {
      traceLine += `\n    !FAULT [${fault.faultCode}/${fault.category}] ${fault.summary}`;
      if (fault.rootCause) traceLine += `\n      rootCause: ${fault.rootCause}`;
      if (fault.suggestedFix) traceLine += `\n      suggestedFix: ${fault.suggestedFix}`;
    }
    fs.appendFileSync(this.tracePath, traceLine + '\n', 'utf8');

    // 3. Emit for live SSE streaming
    this.emit('log', entry);
    return entry;
  }

  debug(phase, iteration, event, message, extra = {}) {
    return this.log({ level: 'DEBUG', phase, iteration, event, message, ...extra });
  }

  info(phase, iteration, event, message, extra = {}) {
    return this.log({ level: 'INFO', phase, iteration, event, message, ...extra });
  }

  warn(phase, iteration, event, message, extra = {}) {
    return this.log({ level: 'WARN', phase, iteration, event, message, ...extra });
  }

  error(phase, iteration, event, message, extra = {}) {
    return this.log({ level: 'ERROR', phase, iteration, event, message, ...extra });
  }

  critical(phase, iteration, event, message, extra = {}) {
    return this.log({ level: 'CRITICAL', phase, iteration, event, message, ...extra });
  }

  query({ level = null, phase = null, agentId = null, iteration = null, search = null, onlyFaults = false, limit = 500 } = {}) {
    const minPriority = level && LEVEL_PRIORITY[level.toUpperCase()] ? LEVEL_PRIORITY[level.toUpperCase()] : 0;
    const q = search ? search.toLowerCase() : null;
    const filtered = this.entries.filter((e) => {
      if (minPriority && (LEVEL_PRIORITY[e.level] || 0) < minPriority) return false;
      if (phase && phase !== 'ALL' && e.phase !== phase) return false;
      if (agentId && agentId !== 'ALL' && e.agentId !== agentId) return false;
      if (iteration !== null && iteration !== '' && iteration !== 'ALL' && Number(e.iteration) !== Number(iteration)) {
        return false;
      }
      if (onlyFaults && !e.fault && e.level !== 'ERROR' && e.level !== 'CRITICAL' && e.level !== 'WARN') {
        return false;
      }
      if (q) {
        const hay = `${e.id} ${e.agentId || ''} ${e.event} ${e.message} ${e.phase} ${JSON.stringify(e.fault || '')} ${JSON.stringify(e.location || '')} ${JSON.stringify(e.data || '')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (limit && filtered.length > limit) {
      return filtered.slice(filtered.length - limit);
    }
    return filtered;
  }

  getFaults() {
    return this.entries.filter((e) => e.fault).map((e) => ({
      eventId: e.id,
      seq: e.seq,
      ts: e.ts,
      iteration: e.iteration,
      phase: e.phase,
      agentId: e.agentId || 'lead-coordinator',
      level: e.level,
      location: e.location,
      ...e.fault,
    }));
  }

  static readRunLogs(runDir) {
    const jsonlPath = path.join(runDir, 'events.jsonl');
    if (!fs.existsSync(jsonlPath)) return [];
    const raw = fs.readFileSync(jsonlPath, 'utf8').trim();
    if (!raw) return [];
    const items = [];
    for (const line of raw.split('\n')) {
      try {
        items.push(JSON.parse(line));
      } catch {
        // ignore partial line
      }
    }
    return items;
  }
}
