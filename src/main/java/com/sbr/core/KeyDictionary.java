package com.sbr.core;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public final class KeyDictionary {
    private final Map<String, Integer> keyToId = new HashMap<>();
    private final List<String> idToKey = new ArrayList<>();

    public synchronized int getOrAdd(String nodeId, String serviceId) {
        String key = nodeId + "|" + serviceId;
        Integer existing = keyToId.get(key);
        if (existing != null) {
            return existing;
        }
        int id = idToKey.size();
        keyToId.put(key, id);
        idToKey.add(key);
        return id;
    }

    public synchronized int getOrAdd(String compositeKey) {
        Integer existing = keyToId.get(compositeKey);
        if (existing != null) {
            return existing;
        }
        int id = idToKey.size();
        keyToId.put(compositeKey, id);
        idToKey.add(compositeKey);
        return id;
    }

    public int lookup(String nodeId, String serviceId) {
        Integer id = keyToId.get(nodeId + "|" + serviceId);
        return id == null ? -1 : id;
    }

    public int lookup(String compositeKey) {
        Integer id = keyToId.get(compositeKey);
        return id == null ? -1 : id;
    }

    public String nameOf(int keyId) {
        return idToKey.get(keyId);
    }

    public int size() {
        return idToKey.size();
    }

    public List<String> allKeys() {
        return Collections.unmodifiableList(idToKey);
    }

    public static KeyDictionary sortedCopy(KeyDictionary source) {
        List<String> names = new ArrayList<>(source.idToKey);
        Collections.sort(names);
        KeyDictionary sorted = new KeyDictionary();
        for (String name : names) {
            sorted.getOrAdd(name);
        }
        return sorted;
    }

    public int[] remapTableTo(KeyDictionary target) {
        int[] map = new int[idToKey.size()];
        Arrays.fill(map, -1);
        for (int i = 0; i < idToKey.size(); i++) {
            map[i] = target.lookup(idToKey.get(i));
        }
        return map;
    }
}
